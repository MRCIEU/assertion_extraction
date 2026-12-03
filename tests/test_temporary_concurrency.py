"""Synthetic live amendment; preserve queued runtime base grants and exact work."""
import copy,hashlib,json,unittest
import test_resource_phases as fixtures
from test_resource_accounting import NOW,CREATED,snapshot
from schema_study.execution.resource_contract import digest,ResourceError
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.resource_project_amendment import effective_project,reservation_concurrency_limit

class ScopedConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.case=fixtures.PhaseTests();self.case.setUp();c=self.case
        c.project['max_concurrency']=2;c.b,c.q=c.phase('initial',1);self.owner,_=c.migrate();self.phases=[]
        for i in (1,2,3,4):
            a,q=c.phase('probe'+str(i),i);a['production_purpose']='bounded_readiness'
            self.owner.register_phase(a,c.profile,c.w,now=NOW);self.phases.append((a,q))
        for a,q in self.phases[:2]:ResourceLedger(c.ledger.path,a,c.profile,c.w).reserve(q,snapshot(records=[c.record]),now=NOW)
        def doc(name,value):
            p=c.root/name;p.write_text(json.dumps(value));return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        self.project={**c.project,'temporary_concurrency':{'limit':3,'state':'approved','authority':'synthetic','valid_from':CREATED,'valid_until':c.project['valid_until'],'execution_ids':[q['execution_id'] for _,q in self.phases[:3]],'confirmation':doc('confirmation.json',{'approved':True,'temporary_concurrency':3}),'permission':doc('permission.json',{'eligible':True,'max_concurrent_allocations':3})}}
        self.amendment={'version':'resource-project-amendment-v1','state':'approved','authority':'synthetic','statement':'exact three validation identities','valid_from':CREATED,'valid_until':c.project['valid_until'],'ledger_path':str(c.ledger.path),'previous_project_sha256':digest(c.project),'new_project_sha256':digest(self.project),'previous_ledger_sha256':hashlib.sha256(c.ledger.path.read_bytes()).hexdigest()}
    def tearDown(self):self.case.tearDown()
    def test_live_scoped_third_reservation_preserves_history_and_blocks_fourth(self):
        c=self.case;before=json.loads(c.ledger.path.read_text());self.owner.amend_project(self.amendment,self.project,now=NOW);after=json.loads(c.ledger.path.read_text())
        for k in ('entries','phases','entry_phases','receipts','project_approval','migration'):self.assertEqual(before[k],after[k])
        self.assertEqual(effective_project(after)['max_concurrency'],2)
        a,q=self.phases[2];ResourceLedger(c.ledger.path,a,c.profile,c.w).reserve(q,snapshot(records=[c.record]),now=NOW)
        self.assertEqual(self.owner.summary()['open_allocations'],3)
        a,q=self.phases[3]
        with self.assertRaisesRegex(ResourceError,'concurrency'):ResourceLedger(c.ledger.path,a,c.profile,c.w).reserve(q,snapshot(records=[c.record]),now=NOW)
    def test_live_amendment_cannot_change_budget_expiry_or_open_identities(self):
        for change in ({'total_gpu_seconds':7200},{'valid_until':'2031-01-01T00:00:00+00:00'},{'max_concurrency':3}):
            project={**self.project,**change};amend={**self.amendment,'new_project_sha256':digest(project)}
            with self.assertRaises(ResourceError):self.owner.amend_project(amend,project,now=NOW)
        project=copy.deepcopy(self.project);project['temporary_concurrency']['execution_ids'][-1]='f'*64
        with self.assertRaises(ResourceError):self.owner.amend_project({**self.amendment,'new_project_sha256':digest(project)},project,now=NOW)
    def test_expired_or_unrelated_proposal_cannot_use_extra_slot(self):
        d=json.loads(self.case.ledger.path.read_text());d['project_approval']=self.project
        self.assertEqual(reservation_concurrency_limit(d,self.phases[3][1],now=NOW),2)
        with self.assertRaises(ResourceError):reservation_concurrency_limit(d,self.phases[2][1],now='2031-01-01T00:00:00+00:00')

if __name__=='__main__':unittest.main()
