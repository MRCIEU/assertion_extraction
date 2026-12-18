"""Synthetic inputs only. No scheduler, model or shared project mutations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from schema_study.execution import semantic_handoff as h
from schema_study.execution.bp1_execution import digest
from schema_study.execution.resource_contract import ResourceError
from schema_study.execution.runtime_binding import integrate, IntegratedBinding
from schema_study.semantics.semantic_runtime import SemanticBinding
from unittest.mock import patch
import test_resource_accounting as resources


NOW = resources.NOW
VERSION = 'synthetic-paired/2'


class Bridge(TestCase):
    def save(self, obj):
        self.num += 1
        path = self.root / str(self.num)
        h.publish_once(path, obj)
        return dict(path=str(path),sha256=digest(path))

    def spec(self, stage, count):
        rows, items = [], []
        for i in range(count):
            kind = ('diagnostic' if stage=='diagnostics' else 'source' if stage.endswith('source')
                    else ('support','completeness')[i%2])
            key = stage + str(i)
            rows.append(dict(cache_key=key,protocol=dict(kind=kind,maximum=32),input_ids_sha256=key,input_tokens=5))
            items.append(dict(item_id=key,input_sha256=key,input_tokens=5,target_tokens=0,
                              output_tokens_max=32,condition=dict(setting='zero_shot',
                              entity='not_applicable',predicate='not_applicable',dataset='synthetic',split='dev')))
        return dict(stage=stage,requests=self.save(rows),items=items,contexts=[['synthetic','dev']]*count,
                    population=stage,version=VERSION,complete=False,preparation_verified=True)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.num = Path(tmp.name).resolve(), 0
        stages = {k:dict(stage=k,version=VERSION,limits=[n,32,s]) for (k,n),s in
                  zip(h.REQUESTS.items(),[600,1500,1500,6600,4200])}
        initial = {k:self.save(self.spec(k,n)) for k,n in h.REQUESTS.items() if not k.endswith('judge')}
        self.package = dict(commit='a'*40,enabled=False,protocol=VERSION,binding='semantic-task-v2',
            design_possible=True,automatic_retry=False,requeue=False,maximum_open=1,contracts=stages,
            limits=[3600,10800],maximum_seconds=14400,verified_inputs=initial,
            expiry_no_later_than='2030-01-02T00:00:00+00:00')
        self.ref = self.save(self.package)
        self.key = h.stable_hash(self.package)
        self.panel = [dict(key=i,reference_positive=True,group='cross_sentence' if i<4 else 'same_sentence',
                        source_key=('controls_source'+str(i) if i<8 else 'pilot_source'+str(i-8)))
                      for i in range(56)]
        self.authority = dict(package=self.ref,researcher=True,institution=True,resource_owner=True,
                              valid_from=resources.CREATED,valid_until=self.package['expiry_no_later_than'])
        self.receipts = {k:self.stage(k) for k in list(stages)[:3]}
        self.diag = [dict(key=i,expected='neutral' if i<20 else 'entailment' if i<42 else None,
                         observed='neutral' if i<8 or i>=41 else 'entailment',parseable=True,
                         causal_probe=i<2) for i in range(48)]
        self.controls = [dict(v,usable_pair=i not in (0,1),traceable=True,relation_retained=i==2,
                              full_retained=False) for i,v in enumerate(self.panel[:8])]
        self.checks = dict.fromkeys(('identity','masking','evidence','no_systematic_failure',
                                     'both_completeness_levels','no_truncation'),True)
        self.decision = dict(package=self.key,passed=True,checks=dict(owner=True),
            estimate={k:dict(conservative=100) for k in ['source','judge']},evidence=self.save(self.receipts))
        self.release = self.save(self.decision)

    def stage(self, name, **kw):
        row = dict(stage=name,package=self.key,receipt=dict(stage=name,state='settled',accepted_by_owner=True))
        if name.endswith('source'):
            spec=self.spec(name.replace('source','judge'),4)
            row.update(inventory=self.save(dict(frozen=True)),spec=self.save(spec),
                       next_requests=spec['requests'],skip_empty=False)
        if name.startswith('pilot'):
            row['receipt']['release']=self.release
        row.update(kw)
        return self.save(row)

    def inspect(self, ref):
        return h.inspect_package(ref,commit='a'*40,approved_hash=ref['sha256'],protocol=VERSION,
                                 verify=lambda pkg:self.panel)

    def pilot(self):
        return h.stage_input(self.ref,'pilot_source',release=self.release,receipts=self.receipts,
                             replay=self.replay)

    def replay(self,*args):
        return self.decision,self.diag,self.controls,self.checks

    def test_five_stages_and_recovery(self):
        self.assertEqual(self.inspect(self.ref),self.package)
        history, refs = [], {}
        for k,n in h.REQUESTS.items():
            self.assertEqual(h.next_event(history,refs)[1],k)
            sec = h.capacity(self.ref,k,history,self.authority,NOW)
            kw = dict(release=self.release,receipts=self.receipts,replay=self.replay) if k.startswith('pilot') else {}
            gate = h.stage_input(self.ref,k,prior=refs.get(k.replace('judge','source')),**kw)
            self.assertEqual(len(gate['items']),4 if k.endswith('judge') else n)
            history.append(dict(stage=k,state='settled',requested=sec,actual=sec,accounting=dict(state='COMPLETED')))
            self.assertEqual(h.next_event(history,refs),('verify_receipt',k))
            refs[k] = self.receipts.get(k) or self.stage(k)
        self.assertEqual(h.next_event(history,refs),('complete',None))
        self.assertEqual(sum(x['requested'] for x in history),14400)
        self.assertEqual(sum(h.REQUESTS.values()),258)
        self.assertRaises(ResourceError,h.capacity,self.ref,'diagnostics',history,self.authority,NOW)

    def test_superseded(self):
        self.assertRaises(ResourceError,self.inspect,dict(self.ref,sha256=h.SUPERSEDED))
        for change in [dict(commit=h.OLD_COMMIT),dict(enabled=True),dict(design_possible=False),
                       dict(automatic_retry=True),dict(requeue=True)]:
            self.assertRaises(ResourceError,self.inspect,self.save(dict(self.package,**change)))
        self.package['contracts']['pilot_judge']['limits'][0]=192
        self.assertRaises(ResourceError,self.inspect,self.save(self.package))

    def test_empty_reference(self):
        self.panel[0]['reference_positive']=False
        self.assertRaises(ResourceError,self.inspect,self.ref)

    def test_duplicate(self):
        self.assertRaises(ResourceError,h.stage_input,self.ref,'diagnostics',used=['diagnostics2'])

    def test_empty_derivation(self):
        ref=self.stage('controls_source',next_requests=self.save([]),skip_empty=True)
        self.assertIsNone(h.stage_input(self.ref,'controls_judge',prior=ref))
        self.assertRaises(ResourceError,h.stage_input,self.ref,'controls_judge',prior=self.receipts['diagnostics'])

    def test_full_zero_accepted_relation_zero_held(self):
        self.assertTrue(self.pilot()['complete'])
        self.controls[2]['relation_retained']=False
        self.assertRaises(ResourceError,self.pilot)

    def test_controls_and_masking(self):
        self.controls[2]['usable_pair']=False
        self.assertRaises(ResourceError,self.pilot)
        self.controls[2]['usable_pair']=True
        self.checks['masking']=False
        self.assertRaises(ResourceError,self.pilot)

    def test_diagnostic_boundaries(self):
        for i,key,val in [(7,'observed','contradiction'),(20,'observed','neutral'),(47,'parseable',False)]:
            old=self.diag[i][key]
            self.diag[i][key]=val
            self.assertRaises(ResourceError,self.pilot)
            self.diag[i][key]=old
        for i in (0,1):
            self.diag[i]['observed']='entailment'
        for i in (10,11):
            self.diag[i]['observed']='neutral'
        self.assertRaises(ResourceError,self.pilot)

    def test_no_bare_pass(self):
        self.release=self.save(dict(self.decision,checks={'other':True}))
        self.assertRaises(ResourceError,self.pilot)
        self.assertRaises(ResourceError,h.stage_input,self.ref,'pilot_source',release=self.release)

    def test_duration(self):
        self.decision['estimate']['source']['conservative']=6601
        self.release=self.save(self.decision)
        self.assertRaises(ResourceError,self.pilot)

    def test_authority(self):
        for key in ('institution','resource_owner','researcher'):
            self.assertRaises(ResourceError,h.capacity,self.ref,'diagnostics',[],
                              dict(self.authority,**{key:False}),NOW)
        self.assertRaises(ResourceError,h.capacity,self.ref,'diagnostics',[],self.authority,
                          self.authority['valid_until'])

    def test_formal_priority(self):
        s=dict(open_allocations=0,blocked=[],outstanding_gpu_seconds=0,remaining_gpu_seconds=9000)
        p=dict(max_concurrency=6,maximum_outstanding_gpu_seconds=8000)
        h.headroom(s,p,remaining_formal=8000,formal_ready=False,seconds=1000)
        for x,ready in [(s,True),(dict(s,remaining_gpu_seconds=8999),False),
                        (dict(s,blocked=['uncertain']),False),(dict(s,open_allocations=6),False)]:
            self.assertRaises(ResourceError,h.headroom,x,p,remaining_formal=8000,formal_ready=ready,seconds=1000)

    def test_lost_response_and_failure(self):
        row=dict(stage='diagnostics',state='pending')
        self.assertEqual(h.next_event([row],{})[0],'await_settlement')
        self.assertEqual(h.next_event([],{},unresolved=True)[0],'inspect_submission')
        self.assertRaises(ResourceError,h.capacity,self.ref,'controls_source',[row],self.authority,NOW)
        row.update(state='settled',accounting=dict(state='FAILED'),actual=38,requested=600)
        self.assertEqual(h.next_event([row],{})[0],'hold_failure')
        self.assertRaises(ResourceError,h.capacity,self.ref,'diagnostics',[row],self.authority,NOW)

    def test_publication(self):
        path=self.root/'handoff'
        h.publish_once(path,dict(a=1))
        h.publish_once(path,dict(a=1))
        self.assertRaises(ResourceError,h.publish_once,path,dict(a=2))

    def test_existing_binding_routes(self):
        for cls,version in [(IntegratedBinding,'integrated-task-v1'),(SemanticBinding,'semantic-task-v1')]:
            with patch.object(cls,'__init__',return_value=None):
                self.assertIsInstance(integrate(dict(mode='inference'),dict(task=dict(version=version))),cls)

    def test_real_ledger_fixture(self):
        # Run the existing ledger and allocation accounting on synthetic CPU files.
        for state in ['COMPLETED','FAILED']:
            case=resources.LedgerTests()
            case.setUp()
            try:
                token=case.submit_intent()
                job=case.p['execution_id']
                case.ledger.bind_job(job,'123')
                snap=resources.snapshot(records=[resources.accounting(token,state=state,elapsed=34)])
                for _ in range(2):
                    e=h.settlement(case.ledger,snap,job,now=NOW)
                    self.assertEqual((e['state'],e['actual_gpu_seconds']),('settled',34))
                self.assertEqual(case.ledger.summary()['completed_gpu_seconds'],34)
            finally:
                case.tearDown()

    def test_raw_receipt_and_exit_code(self):
        import json
        gate = h.stage_input(self.ref,'diagnostics')
        ref = self.save(gate)
        work = self.save(dict(semantic_acceptance=ref))
        task = self.save(dict(stage='diagnostics',rows=gate['requests'],version='semantic-task-v2',
                              resource_workload=work,source_acceptance=ref))
        plan = dict(execution_id='run',resource_identity=dict(model='synthetic'),output_dir=str(self.root),
                    reservation_id='token',repository_commit='a'*40,resources=dict(walltime_seconds=600),
                    manifests=dict(task=task,approval=work))
        manifest = self.save(plan)
        entry = dict(state='settled',job_id='123',execution_manifest_sha256=manifest['sha256'],
                     token='token',runtime_claimed=True,proposal=dict(execution_id='run'),
                     accounting=dict(job_id='123',token='token',state='COMPLETED',restarts=0,
                                     allocated_gpus=1,elapsed_seconds=17),
                     actual_gpu_seconds=17,reserved_gpu_seconds=600)
        raw = self.root/'predictions.PRIVATE.jsonl'
        records=[dict(request_id=q['item_id'],token_ids_sha256=q['input_sha256'],status='pending',
                      execution_status='completed',resource_record_id='run',execution=plan['resource_identity'])
                 for q in gate['items']]
        raw.write_text(''.join(json.dumps(x)+'\n' for x in records))
        out=self.root/'semantic_results.PRIVATE.json'
        h.publish_once(out,dict(results=records,raw_ledger_sha256=digest(raw),complete=True,
                       resource_record_id='run',execution=plan['resource_identity'],trailing_partial_line=False))
        (self.root/'SEMANTIC_COMPLETE').write_text(digest(out))
        terminal=['123','COMPLETED','0:0']
        result=h.owner_record(entry,manifest,terminal,ref)
        self.assertEqual(result['actual'],17)
        with self.assertRaises(ResourceError):
            h.owner_record(entry,manifest,['123','COMPLETED','1:0'],ref)
        from unittest.mock import Mock
        process=Mock(return_value=self.save(dict(stage='diagnostics',receipt=result,package=self.key)))
        options=dict(now=NOW,directory=self.root,process=process)
        with patch.object(h,'settlement',return_value=entry):
            for _ in range(2):
                self.assertEqual(h.process_terminal(None,None,manifest,terminal,ref,**options),
                                 ('processed',process.return_value))
            process.return_value=self.stage('controls_source')
            self.assertRaises(ResourceError,h.process_terminal,None,None,manifest,terminal,ref,**options)
        raw.write_text('')
        with self.assertRaises(ValueError):
            h.owner_record(entry,manifest,terminal,ref)

    def test_central_preflight(self):
        from types import SimpleNamespace
        from contextlib import nullcontext
        gate=h.stage_input(self.ref,'diagnostics')
        ref=self.save(gate)
        p=dict(max_concurrency=6,maximum_outstanding_gpu_seconds=302400)
        data=dict(version='resource-ledger-v2.1',entries={},project_approval=p)
        ledger=SimpleNamespace(_locked=nullcontext,_load=lambda:data,_summary=lambda d:
            dict(remaining_gpu_seconds=15000,open_allocations=0,outstanding_gpu_seconds=0,blocked=[]))
        approval=dict(semantic_acceptance=ref,automatic_retry=False,automatic_requeue=False)
        w=dict(semantic_acceptance=ref,units=[dict(unit_id='one',items=gate['items'])])
        task=dict(source_acceptance=ref,version=self.package['binding'],stage='diagnostics',
                  rows=gate['requests'],population_id=gate['population'],
                  protocol=self.package['contracts']['diagnostics'])
        proposal=dict(retry_of=[],requests=48,walltime_seconds=600,gpus=1,unit_ids=['one'])
        binding=SimpleNamespace(ledger=ledger,task=task,refs=dict(approval=approval),proposal=proposal,
            workload=w,task_version=task['version'],profile={},plan=dict(repository_commit='a'*40,
            mode='inference',synthetic=False,limits=dict(max_requests=48,micro_batch_size=1,max_new_tokens=32),
            resources=dict(gpus=1,gres='gpu:rtx_3090:1',min_gpu_memory_mib=23000)))
        kw=dict(now=NOW,remaining_formal=13000,formal_ready=False,unresolved=False,
                verify=lambda pkg:self.panel,replay=self.replay,receipts={},
                release_pin=dict(commit='a'*40,approved_hash=self.ref['sha256'],protocol=VERSION))
        grant=dict(maximum_workers=1,maximum_attempts=1,institutional_permission=True,
                   confirmation=self.save(self.authority))
        module='schema_study.execution.work_package_authority.'
        with patch(module+'validate_authority',return_value=grant), patch(module+'validate_derived_attempt') as check:
            self.assertEqual(h.preflight(binding,ref,**kw),600)
            check.assert_called_once()
            self.assertRaises(ResourceError,h.preflight,binding,ref,**dict(kw,unresolved=True))
            self.assertRaises(ResourceError,h.preflight,binding,ref,**dict(kw,formal_ready=True))
            self.assertRaises(ResourceError,h.preflight,binding,ref,**dict(kw,remaining_formal=14500))
