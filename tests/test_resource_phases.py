"""Synthetic 3900/117 accounting, migration, phase and explicit retry regressions."""
import copy
import hashlib
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from schema_study.execution.resource_contract import ResourceError, digest
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.resource_phases import bundle
from schema_study.execution.resource_bridge import stage4c_fields
from test_resource_accounting import fixture, proposal, resign, snapshot, accounting, queue_row, NOW, CREATED


def bind(ledger,p,approval,root,token):
    m=stage4c_fields(p,token,approval)
    m.update(contract='bp1-execution/v1',resources={**approval['scheduler'],'gpus':1,'walltime_seconds':p['walltime_seconds'],'nodes':1,'tasks':1})
    path=root/(p['execution_id']+'.json');path.write_text(json.dumps(m))
    return ledger.bind_execution_manifest(p['execution_id'],path)


def compete(path,a,p,w,q,records,barrier,result):
    try:
        ledger=ResourceLedger(path,a,p,w);barrier.wait(timeout=10)
        ledger.reserve(q,snapshot(records=records),now=NOW);result.put('reserved')
    except ResourceError:result.put('blocked')


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='synthetic-phase-');self.root=Path(self.tmp.name).resolve()
        self.a,self.profile,self.w,*_=fixture(self.root);self.a['total_gpu_seconds']=3900
        self.ledger=ResourceLedger(self.a['ledger_path'],self.a,self.profile,self.w);self.ledger.initialize(now=CREATED)
        self.old=proposal(self.a,self.w);token=self.ledger.reserve(self.old,snapshot(),now=NOW)
        bind(self.ledger,self.old,self.a,self.root,token);self.ledger.begin_submission(self.old['execution_id'],snapshot(),now=NOW)
        self.ledger.bind_job(self.old['execution_id'],'123')
        self.record=accounting(token,state='FAILED',elapsed=117)
        self.ledger.reconcile(snapshot(records=[self.record]),now=NOW)
        self.project={'version':'resource-project-approval-v1','state':'approved','approval_id':'synthetic-project-cap',
            'project_id':self.a['project_id'],'ledger_path':self.a['ledger_path'],'authority':'synthetic-test-only','statement':'Synthetic fixture, not execution approval',
            'total_gpu_seconds':3900,'max_concurrency':1,'valid_from':CREATED,'valid_until':'2030-01-05T00:00:00+00:00'}
        self.b,self.q=self.phase('diagnostic',1)

    def tearDown(self):self.tmp.cleanup()

    def phase(self,name,index,*,retry=(),wall=180,ceiling=500):
        a=copy.deepcopy(self.a);a.update(approval_id=name,budget_id=name,total_gpu_seconds=ceiling,max_walltime_seconds=3900,
            valid_until=self.project['valid_until'],phase_authorisation='explicit_new_execution_phase',project_approval_sha256=digest(self.project))
        q=proposal(a,self.w,index,wall);q.update(attempt_id='attempt-'+name,retry_of=list(retry),output_destination=a['output_root']+'/'+name+'-'+str(index));resign(q)
        a['execution_attempts']=[{k:q[k] for k in ('attempt_id','execution_id','retry_of')}]
        return a,q

    def grant(self):
        return {'version':'resource-migration-approval-v1','state':'approved','authority':'synthetic-test-only','statement':'Synthetic one-way migration',
            'valid_from':CREATED,'valid_until':self.project['valid_until'],'ledger_path':str(self.ledger.path),'project_id':self.a['project_id'],
            'original_ledger_sha256':hashlib.sha256(self.ledger.path.read_bytes()).hexdigest(),
            'original_approval_sha256':digest(self.a),'original_bundle_sha256':bundle(self.a,self.profile,self.w)['sha256'],
            'project_approval_sha256':digest(self.project),'new_phase_sha256':digest(self.b)}

    def migrate(self,*,now=NOW):
        g=self.grant();self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=now)
        return ResourceLedger(self.a['ledger_path'],self.b,self.profile,self.w),g

    def test_117_spent_3783_remains_and_phase_is_not_added_to_project(self):
        original=json.loads(self.ledger.path.read_text());new,_=self.migrate();s=new.summary()
        self.assertEqual((s['completed_gpu_seconds'],s['outstanding_gpu_seconds'],s['remaining_gpu_seconds']),(117,0,3783))
        self.assertEqual(s['project_gpu_ceiling_seconds'],3900);self.assertEqual(s['phase_remaining_gpu_seconds'],500)
        after=json.loads(self.ledger.path.read_text())
        for field in ('entries','receipts','blocked'):self.assertEqual(after[field],original[field])
        self.assertEqual(after['events'][:len(original['events'])],original['events'])
        self.assertEqual(after['phases'][digest(self.a)]['approval'],self.a)
        self.assertEqual(after['phases'][digest(self.a)]['workload'],self.w)

    def test_new_approval_and_exact_attempt_binding(self):
        new,_=self.migrate();altered={**self.b,'statement':'changed'}
        with self.assertRaises(ResourceError):ResourceLedger(self.a['ledger_path'],altered,self.profile,self.w).summary()
        q=resign({**self.q,'output_destination':self.b['output_root']+'/different'})
        with self.assertRaisesRegex(ResourceError,'attempt'):new.reserve(q,snapshot(records=[self.record]),now=NOW)
        new.reserve(self.q,snapshot(records=[self.record]),now=NOW)
        with self.assertRaises(ResourceError):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)

    def test_phase_budget_overflow(self):
        self.b,self.q=self.phase('small',1,ceiling=100);new,_=self.migrate()
        with self.assertRaisesRegex(ResourceError,'Phase GPU budget'):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)

    def test_phase_cumulative_spend_is_not_reset_for_next_attempt(self):
        self.b,self.q=self.phase('cumulative',1,wall=420,ceiling=500)
        q2=proposal(self.b,self.w,index=2,wall=180)
        q2.update(attempt_id='cumulative-second',retry_of=[],output_destination=self.b['output_root']+'/second');resign(q2)
        self.b['execution_attempts'].append({k:q2[k] for k in ('attempt_id','execution_id','retry_of')})
        new,_=self.migrate();snap=snapshot(records=[self.record]);token=new.reserve(self.q,snap,now=NOW)
        bind(new,self.q,self.b,self.root,token);new.begin_submission(self.q['execution_id'],snap,now=NOW)
        failed=accounting(token,state='FAILED',elapsed=400,job_id='789')
        snap=snapshot(records=[self.record,failed]);new.reconcile(snap,now=NOW)
        self.assertEqual(new.summary()['phase_remaining_gpu_seconds'],100)
        with self.assertRaisesRegex(ResourceError,'Phase GPU budget'):new.reserve(q2,snap,now=NOW)
        self.assertEqual(new.summary()['completed_gpu_seconds'],517)

    def test_original_scheduler_scope_retained_when_new_phase_partition_changes(self):
        profile={**self.profile,'partition':'synthetic-diagnostic-partition'}
        self.b['scheduler']={**self.b['scheduler'],'partition':profile['partition'],'profile_sha256':digest(profile)}
        self.q['scheduler']=self.b['scheduler'];resign(self.q)
        self.b['execution_attempts']=[{k:self.q[k] for k in ('attempt_id','execution_id','retry_of')}]
        g=self.grant();self.ledger.migrate_to_v21(g,self.project,self.b,profile,self.w,now=NOW)
        new=ResourceLedger(self.a['ledger_path'],self.b,profile,self.w)
        self.assertFalse(new.reconcile(snapshot(records=[self.record]),now=NOW)['blocked'])
        self.assertEqual(new.summary()['completed_gpu_seconds'],117)

    def test_project_budget_overflow_even_with_larger_phase(self):
        self.b,self.q=self.phase('large',1,wall=3840,ceiling=5000);new,_=self.migrate()
        with self.assertRaisesRegex(ResourceError,'Project GPU budget'):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)
        self.assertEqual(new.summary()['project_gpu_ceiling_seconds'],3900)

    def test_phase_cumulative_workload_ceiling(self):
        self.b['limits']['requests']=0;new,_=self.migrate()
        with self.assertRaises(ResourceError):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)

    def test_previous_phase_outstanding_reservation_preserved(self):
        oldpending=proposal(self.a,self.w,index=2,wall=600)
        self.ledger.reserve(oldpending,snapshot(records=[self.record]),now=NOW)
        new,_=self.migrate();self.assertEqual(new.summary()['outstanding_gpu_seconds'],600)
        self.assertEqual(new.summary()['remaining_gpu_seconds'],3183)
        with self.assertRaisesRegex(ResourceError,'concurrency'):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)

    def test_cross_phase_concurrency_in_separate_processes(self):
        new,_=self.migrate();c,q2=self.phase('phase-two',2)
        new.register_phase(c,self.profile,self.w,now=NOW)
        context=multiprocessing.get_context('spawn');barrier=context.Barrier(2);results=context.Queue()
        workers=[context.Process(target=compete,args=(self.a['ledger_path'],a,self.profile,self.w,q,[self.record],barrier,results)) for a,q in ((self.b,self.q),(c,q2))]
        for w in workers:w.start()
        for w in workers:w.join(20);self.assertEqual(w.exitcode,0)
        self.assertEqual(sorted(results.get(timeout=5) for _ in workers),['blocked','reserved'])
        self.assertEqual(new.summary()['open_allocations'],1)

    def test_expired_original_approval_still_reconciles_original_scheduler(self):
        late='2030-01-03T12:00:00+00:00';new,_=self.migrate(now=late)
        s=snapshot(records=[self.record]);s['captured_at']=late
        self.assertEqual(new.reconcile(s,now=late)['completed_gpu_seconds'],117)
        wrong=copy.deepcopy(self.record);wrong['partition']='wrong-phase-partition'
        self.assertTrue(new.reconcile({**s,'accounting':[wrong]},now=late)['blocked'])

    def test_uncertain_submission_keeps_reservation_and_recovers_by_token(self):
        new,_=self.migrate();s=snapshot(records=[self.record]);token=new.reserve(self.q,s,now=NOW)
        bind(new,self.q,self.b,self.root,token);new.begin_submission(self.q['execution_id'],s,now=NOW)
        waiting=new.reconcile(s,now=NOW);self.assertEqual(waiting['outstanding_gpu_seconds'],180);self.assertTrue(waiting['blocked'])
        record=accounting(token,state='FAILED',elapsed=20,job_id='456')
        done=new.reconcile(snapshot(records=[self.record,record]),now=NOW)
        self.assertEqual(done['completed_gpu_seconds'],137);self.assertEqual(done['phase_completed_gpu_seconds'],20)
        self.assertEqual(done['outstanding_gpu_seconds'],0);self.assertFalse(done['blocked'])

    def test_retry_needs_exact_new_attempt_and_retains_old_cost(self):
        self.b,self.q=self.phase('retry',0,retry=[self.old['execution_id']]);new,_=self.migrate()
        token=new.reserve(self.q,snapshot(records=[self.record]),now=NOW)
        self.assertTrue(token);self.assertEqual(new.summary()['completed_gpu_seconds'],117)
        self.assertEqual(len(json.loads(new.path.read_text())['entries']),2)
        with self.assertRaises(ResourceError):new.reserve(self.old,snapshot(records=[self.record]),now=NOW)

    def test_unapproved_retry_and_inexact_retry_lineage_rejected(self):
        for lineage in ([],['f'*64]):
            with self.subTest(lineage=lineage):
                # Unique directories isolate each migration fixture.
                a,q=self.phase('bad-'+str(len(lineage)),0,retry=lineage)
                if not self.ledger._marker('committed.json').exists():new,_=self.migrate()
                else:new=ResourceLedger(self.a['ledger_path'],self.b,self.profile,self.w)
                new.register_phase(a,self.profile,self.w,now=NOW)
                other=ResourceLedger(self.a['ledger_path'],a,self.profile,self.w)
                with self.assertRaisesRegex(ResourceError,'Retry approval'):other.reserve(q,snapshot(records=[self.record]),now=NOW)

    def test_accepted_partial_output_reused_even_after_failed_job(self):
        receipt={'accepted':True,'unit_sha256':digest(self.w['units'][0]),'artifact_sha256':'e'*64}
        self.ledger.record_accepted(self.old['execution_id'],{'unit-0':receipt})
        self.b,self.q=self.phase('retry-accepted',0,retry=[self.old['execution_id']]);new,_=self.migrate()
        self.assertEqual(new.reusable_outputs(['unit-0'])['unit-0']['receipt'],receipt)
        with self.assertRaisesRegex(ResourceError,'Accepted scientific outputs'):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)
        self.assertEqual(new.summary()['completed_gpu_seconds'],117)

    def test_phase_cannot_mutate_other_phase_entry(self):
        new,_=self.migrate()
        with self.assertRaisesRegex(ResourceError,'another approval phase'):new.record_accepted(self.old['execution_id'],{})

    def test_migration_requires_explicit_grants(self):
        for field in ('state','original_ledger_sha256','new_phase_sha256','original_bundle_sha256'):
            g=self.grant();g[field]='wrong'
            with self.subTest(field=field),self.assertRaises(ResourceError):self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        self.assertEqual(json.loads(self.ledger.path.read_text())['version'],'resource-ledger-v2')

    def test_crash_after_intent_recover_with_same_grant(self):
        g=self.grant();raw=self.ledger.path.read_bytes()
        with patch.object(self.ledger,'_save',side_effect=OSError('synthetic interrupted rename')):
            with self.assertRaises(OSError):self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        self.assertEqual(self.ledger.path.read_bytes(),raw)
        with self.assertRaisesRegex(ResourceError,'Migration pending'):self.ledger.summary()
        self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        self.assertEqual(self.ledger.summary()['completed_gpu_seconds'],117)

    def test_crash_after_replace_before_committed_marker(self):
        g=self.grant();original=self.ledger._exclusive_durable
        def fail_commit(path,raw):
            if path==self.ledger._marker('committed.json'):raise OSError('synthetic commit interruption')
            original(path,raw)
        with patch.object(self.ledger,'_exclusive_durable',side_effect=fail_commit):
            with self.assertRaises(OSError):self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        with self.assertRaisesRegex(ResourceError,'not durable'):self.ledger.summary()
        self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        self.assertEqual(self.ledger.summary()['completed_gpu_seconds'],117)

    def test_idempotent_migration_never_rewinds_new_reservations(self):
        new,g=self.migrate();new.reserve(self.q,snapshot(records=[self.record]),now=NOW)
        raw=new.path.read_bytes();self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        self.assertEqual(new.path.read_bytes(),raw);self.assertEqual(new.summary()['outstanding_gpu_seconds'],180)

    def test_missing_corrupted_or_changed_original_rejected(self):
        g=self.grant();raw=self.ledger.path.read_bytes()
        for bad in (b'{bad',raw+b' '):
            self.ledger.path.write_bytes(bad)
            with self.assertRaises(ResourceError):self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        self.ledger.path.unlink()
        with self.assertRaises(ResourceError):self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)

    def test_v2_rollback_and_initialize_after_missing_ledger_rejected(self):
        raw=self.ledger.path.read_bytes();new,g=self.migrate();new.path.write_bytes(raw)
        with self.assertRaises(ResourceError):new.summary()
        with self.assertRaisesRegex(ResourceError,'Rollback'):self.ledger.migrate_to_v21(g,self.project,self.b,self.profile,self.w,now=NOW)
        new.path.unlink()
        with self.assertRaises(ResourceError):self.ledger.initialize(now=NOW)

    def test_corrupted_snapshot_or_lost_spend_rejected(self):
        new,_=self.migrate();data=json.loads(new.path.read_text());data['entries'][self.old['execution_id']]['actual_gpu_seconds']=0
        new.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ResourceError,'Historical usage lost'):new.summary()

    def test_failed_migration_retains_blocked_state(self):
        data=json.loads(self.ledger.path.read_text());data['blocked']=['synthetic unresolved discrepancy'];self.ledger.path.write_text(json.dumps(data))
        new,_=self.migrate();self.assertEqual(new.summary()['blocked'],['synthetic unresolved discrepancy'])
        with self.assertRaises(ResourceError):new.reserve(self.q,snapshot(records=[self.record]),now=NOW)


if __name__=='__main__':unittest.main()
