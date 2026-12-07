"""Isolated synthetic governance regression; no production ledger access."""
import copy,hashlib,json,tempfile,unittest,concurrent.futures
from pathlib import Path
from unittest.mock import patch
from schema_study.execution.resource_contract import ResourceError,digest
from schema_study.execution.resource_ledger import ResourceLedger
from test_resource_phases import PhaseTests,bind
from test_resource_accounting import NOW,snapshot

def block_child(path,a,p,w):
    ledger=ResourceLedger(path,a,p,w)
    with ledger._locked():
        d=ledger._load();d['blocked'].append('synthetic other-process revocation');ledger._save(d)

class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.base=PhaseTests();self.base.setUp();self.ledger,_=self.base.migrate()
        b=self.base;self.key=b.q['execution_id'];tok=self.ledger.reserve(b.q,snapshot(records=[b.record]),now=NOW)
        bind(self.ledger,b.q,b.b,b.root,tok)
        with self.ledger._locked():
            d=self.ledger._load();d['entries'][self.key].update(state='running',runtime_claimed=True,job_id='789');self.ledger._save(d)
    def tearDown(self):self.base.tearDown()
    def check(self,**kwargs):return self.ledger.check_runtime_claim(self.key,'789',now=kwargs.pop('now',NOW),**kwargs)
    def change(self,fn):
        with self.ledger._locked():
            d=self.ledger._load();fn(d);self.ledger._save(d)
    def test_hit_and_mutations_still_full(self):
        self.assertTrue(self.check());self.assertTrue(self.check());self.assertEqual(self.ledger._runtime_history.full_validations,1)
        with patch.object(self.ledger,'_load',wraps=self.ledger._load) as full:self.ledger.summary();self.assertEqual(full.call_count,1)
    def test_expiry_on_unchanged_bytes(self):
        self.check()
        with self.assertRaises(ResourceError):self.check(now='2031-01-01T00:00:00+00:00')
        self.assertIsNone(self.ledger._runtime_history.data)
    def test_block_and_clear_requires_new_full_validation(self):
        self.check();self.change(lambda d:d['blocked'].append('synthetic revocation'))
        with self.assertRaises(ResourceError):self.check()
        self.change(lambda d:d['blocked'].clear());self.assertTrue(self.check())
        self.assertEqual(self.ledger._runtime_history.full_validations,3)
    def test_revocation_and_claim_loss(self):
        for field,value in [('revoked',True),('runtime_claimed',False),('job_id','000')]:
            self.check();old={}
            def change(d):old.update(d['entries'][self.key]);d['entries'][self.key][field]=value
            self.change(change)
            with self.assertRaises(ResourceError):self.check()
            self.change(lambda d:d['entries'].__setitem__(self.key,old))
    def test_dependency_same_size_and_time_invalidation(self):
        p=self.base.root/'bound.json';p.write_text('aaaa');ref={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        self.check(dependencies=[ref]);import os;st=p.stat();p.write_text('bbbb');os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
        with self.assertRaises(ResourceError):self.check(dependencies=[ref])
    def test_missing_and_linked_dependencies_fail(self):
        self.check();p=self.ledger._marker('snapshot.json');raw=p.read_bytes();p.unlink()
        with self.assertRaises(ResourceError):self.check()
        other=self.base.root/'other';other.write_bytes(raw);p.symlink_to(other)
        with self.assertRaises(ResourceError):self.check()
    def test_bad_bytes_and_validation_failure_never_cache(self):
        self.check();self.ledger.path.write_text('{')
        with self.assertRaises(ValueError):self.check()
        self.assertIsNone(self.ledger._runtime_history.data)
    def test_manifest_identity(self):
        self.check()
        with self.assertRaises(ResourceError):self.check(manifest_sha256='0'*64)
    def test_same_process_concurrency(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            self.assertTrue(all(pool.map(lambda _:self.check(),range(32))))
        self.assertEqual(self.ledger._runtime_history.full_validations,1)
    def test_other_process_change_invalidates_cached_parent(self):
        import multiprocessing
        self.check();l=self.ledger
        worker=multiprocessing.get_context('spawn').Process(target=block_child,args=(str(l.path),l.approval,l.profile,l.workload))
        worker.start();worker.join(15);self.assertEqual(worker.exitcode,0)
        with self.assertRaises(ResourceError):self.check()
    def test_phase_limit_change_is_not_reused(self):
        self.check();self.ledger.approval['max_walltime_seconds']=1
        with self.assertRaises(ResourceError):self.check()
    def test_nested_authority_evidence_is_byte_bound(self):
        from schema_study.execution.validated_history import authority_dependencies,ValidatedHistory
        p=self.base.root/'permission.json';p.write_text(json.dumps({'eligible':True}))
        grant=self.base.root/'grant.json';g={'state':'approved','valid_from':'2030-01-01T00:00:00+00:00','valid_until':'2030-01-02T00:00:00+00:00','resource_permission':{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}}
        grant.write_text(json.dumps(g));approval={'delegated_work_package':{'path':str(grant),'sha256':hashlib.sha256(grant.read_bytes()).hexdigest()}}
        refs,root=authority_dependencies(approval);self.assertEqual(len(refs),2)
        cache=ValidatedHistory();cache.authority=root;cache.live_authority_check(NOW)
        with self.assertRaises(ResourceError):cache.live_authority_check('2031-01-01T00:00:00+00:00')
        p.write_text(json.dumps({'eligible':False}))
        with self.assertRaises(ResourceError):authority_dependencies(approval)
    def test_failed_lock_does_not_grant(self):
        self.check()
        with patch.object(self.ledger,'_locked',side_effect=ResourceError('synthetic lock failure')),self.assertRaises(ResourceError):self.check()
    def test_changes_during_full_validation_rejected(self):
        original=self.ledger._load
        def race():
            d=original();self.ledger._marker('intent.json').unlink();self.ledger._marker('intent.json').write_text('changed');return d
        with patch.object(self.ledger,'_load',side_effect=race),self.assertRaises(ResourceError):self.check()
        self.assertIsNone(self.ledger._runtime_history.data)

if __name__=='__main__':unittest.main()
