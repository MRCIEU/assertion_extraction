import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from schema_study import checkpoint_retention as cr


def hold_reader(path, entered, release):
    with cr.checkpoint_reader(path):
        entered.set(); release.wait(5)


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve(); self.root = self.base / 'condition/checkpoints'
        self.binding = 'fixed-condition'

    def tearDown(self): self.tmp.cleanup()

    def checkpoint(self, step, fail=False):
        header = dict(binding=self.binding, step=step, cursor=step*16, epoch=0,
                      resume_boundary='completed_optimizer_step')
        def writer(p):
            (p/'model.pt').write_text('synthetic-weights-'+str(step))
            if fail: raise InterruptedError('synthetic interrupted payload')
            (p/'training_state.pt').write_text(json.dumps(dict(optimizer={'step':step}, scheduler={'step':step},
                rng={'python':step,'numpy':step,'torch':step,'cuda':step},global_step=step,data_cursor=step*16)))
        return cr.publish(self.root, header, writer, synthetic=True)

    def ref(self, path): return dict(path=str(path), sha256=cr.digest(path))

    def dependencies(self, **extra):
        p = self.base / 'dependencies.json'
        cr.atomic(p, dict(binding=self.binding, complete=True, all_consumers_use_publication_lock=True, **extra))
        return self.ref(p)

    def readback(self, p):
        # Real new Python process reads the synthetic state; no neural library.
        script = "import json,sys;from pathlib import Path;p=Path(sys.argv[1]);s=json.loads((p/'training_state.pt').read_text());assert all(k in s for k in ['optimizer','scheduler','rng','global_step','data_cursor']);assert (p/'model.pt').read_text().startswith('synthetic-weights-');print('PASSED')"
        self.assertEqual(subprocess.check_output([sys.executable,'-c',script,str(p)], text=True).strip(), 'PASSED')
        receipt = self.base / (p.name+'.readback.json')
        cr.atomic(receipt, dict(binding=self.binding, synthetic=True, status='PASSED',fresh_process=True,
            checkpoint=str(p), files_sha256=cr.digest(p/'files.json'),
            checks={k:True for k in ['weights','optimizer','scheduler','rng','global_step','data_cursor']}))
        return self.ref(receipt)

    def plan(self, paths, **dependencies):
        return cr.retirement_plan(self.root,self.dependencies(**dependencies),[self.readback(p) for p in paths[-2:]])

    def test_atomic_publication_complete_and_cursor(self):
        p=self.checkpoint(1);v=cr.inspect(p,self.binding)
        self.assertEqual(v['header']['cursor'],16);self.assertTrue((p/'COMPLETE').exists())

    def test_failed_publication_preserves_previous(self):
        p=self.checkpoint(1);before=cr.digest(p/'files.json')
        with self.assertRaises(InterruptedError):self.checkpoint(2,True)
        self.assertEqual(cr.digest(p/'files.json'),before);self.assertEqual(len(list(self.root.glob('step-*'))),1)
        self.assertEqual(len(list(self.root.glob('.pending-*'))),1)

    def test_interrupted_rename_not_accepted(self):
        with patch.object(cr.os,'rename',side_effect=OSError('synthetic failure')):
            with self.assertRaises(OSError):self.checkpoint(1)
        self.assertFalse(list(self.root.glob('step-*')));self.assertTrue(list(self.root.glob('.pending-*')))

    def test_corrupt_complete_denied(self):
        p=self.checkpoint(1);(p/'COMPLETE').write_text('bad')
        with self.assertRaises(ValueError):cr.inspect(p)

    def test_corrupt_payload_denied(self):
        p=self.checkpoint(1);(p/'training_state.pt').write_text('{}')
        with self.assertRaises(ValueError):cr.inspect(p)

    def test_missing_member_and_links_denied(self):
        p=self.checkpoint(1);(p/'unexpected').symlink_to('/tmp')
        with self.assertRaises(ValueError):cr.inspect(p)

    def test_latest_previous_retained(self):
        paths=[self.checkpoint(i) for i in [1,2,3,4]];plan=self.plan(paths)
        self.assertEqual([x['step'] for x in plan['eligible']],[1,2])
        self.assertEqual(set(plan['protected']),{str(p) for p in paths[-2:]})

    def test_no_readback_no_retirement(self):
        paths=[self.checkpoint(i) for i in [1,2,3]]
        p=cr.retirement_plan(self.root,self.dependencies(),[])
        self.assertEqual(p['eligible'],[]);self.assertIsNotNone(p['blocked_reason'])

    def test_corrupt_readback_ref_denied(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];ref=self.readback(paths[-1]);Path(ref['path']).write_text('{}')
        with self.assertRaises(ValueError):cr.retirement_plan(self.root,self.dependencies(),[ref])

    def test_active_and_pending_references_protected(self):
        paths=[self.checkpoint(i) for i in [1,2,3,4]]
        p=self.plan(paths,active=[str(paths[0])],pending_restoration=[str(paths[1])])
        self.assertEqual(p['eligible'],[])

    def test_best_dev_and_final_protected(self):
        paths=[self.checkpoint(i) for i in [1,2,3,4]]
        cr.atomic(self.root.parent/'best.json',{'checkpoint':str(paths[0])})
        cr.atomic(self.root.parent/'completion.json',{'selected_checkpoint':str(paths[1])})
        self.assertEqual(self.plan(paths)['eligible'],[])

    def test_incomplete_reference_inventory_denied(self):
        self.checkpoint(1);p=self.base/'refs.json';cr.atomic(p,dict(binding=self.binding,complete=False))
        with self.assertRaises(ValueError):cr.retirement_plan(self.root,self.ref(p),[])

    def test_stale_plan_cannot_retire(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];plan=self.plan(paths);self.dependencies(active=[str(paths[0])])
        with self.assertRaises(ValueError):cr.retire_synthetic(plan,paths[0],'op1')
        self.assertTrue(paths[0].exists())

    def test_duplicate_retirement_idempotent_and_provenance(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];plan=self.plan(paths)
        a=cr.retire_synthetic(plan,paths[0],'op1');b=cr.retire_synthetic(plan,paths[0],'op1')
        self.assertEqual(a,b);self.assertFalse(a['weights_available']);self.assertIn('files',a['checkpoint_identity'])
        with self.assertRaises(ValueError):cr.retire_synthetic(plan,paths[0],'another')

    def test_interrupted_retirement_recovers(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];plan=self.plan(paths)
        with self.assertRaises(InterruptedError):cr.retire_synthetic(plan,paths[0],'op1',interrupt_after_rename=True)
        self.assertTrue((self.root/('.retiring-'+paths[0].name)).exists())
        self.assertEqual(cr.retire_synthetic(plan,paths[0],'op1')['state'],'RETIRED')

    def test_new_reference_stops_interrupted_retirement(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];plan=self.plan(paths)
        with self.assertRaises(InterruptedError):cr.retire_synthetic(plan,paths[0],'op1',interrupt_after_rename=True)
        self.dependencies(active=[str(paths[0])])
        with self.assertRaises(ValueError):cr.retire_synthetic(plan,paths[0],'op1')

    def test_concurrent_reader_delays_retirement(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];plan=self.plan(paths)
        ctx=multiprocessing.get_context('spawn');entered=ctx.Event();release=ctx.Event()
        process=ctx.Process(target=hold_reader,args=(str(paths[0]),entered,release));process.start()
        self.assertTrue(entered.wait(5));timer=threading.Timer(.3,release.set);timer.start();start=time.monotonic()
        cr.retire_synthetic(plan,paths[0],'op1');elapsed=time.monotonic()-start;process.join(5);timer.join()
        self.assertGreaterEqual(elapsed,.25);self.assertEqual(process.exitcode,0)

    def test_real_scope_deletion_denied(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];plan=self.plan(paths)
        scope=cr.read(self.root/'.retention-scope.json');scope['synthetic']=False;cr.atomic(self.root/'.retention-scope.json',scope)
        with self.assertRaises(ValueError):cr.retire_synthetic(plan,paths[0],'op1')

    def test_final_export_separate_no_optimizer_and_immutable(self):
        p=self.checkpoint(1);e=self.base/'selection.json';cr.atomic(e,{'selected':str(p),'metrics_preserved':True})
        dest=cr.export_final(p,self.base/'final',[self.ref(e)])
        doc=cr.inspect_final(dest,self.binding);self.assertFalse(doc['resumable']);self.assertNotIn('training_state.pt',doc['files'])
        with self.assertRaises(ValueError):cr.export_final(p,dest,[self.ref(e)])
        self.assertTrue(p.exists())

    def test_completed_final_acceptance_releases_resume_states_only(self):
        paths=[self.checkpoint(i) for i in [1,2,3]];e=self.base/'selection.json';cr.atomic(e,{'selected':str(paths[0])})
        dest=cr.export_final(paths[0],self.base/'final',[self.ref(e)])
        cr.atomic(self.root.parent/'best.json',{'checkpoint':str(paths[0])})
        cr.atomic(self.root.parent/'completion.json',{'selected_checkpoint':str(paths[0])})
        a=self.base/'final_acceptance.json';cr.atomic(a,dict(binding=self.binding,synthetic=True,status='PASSED',fresh_process=True,
            all_training_and_selection_complete=True,metrics_and_selection_evidence_preserved=True,final_manifest_ref=self.ref(dest/'FINAL_MODEL.json')))
        plan=cr.retirement_plan(self.root,self.dependencies(completed_final_acceptance=self.ref(a)),[])
        self.assertEqual(len(plan['eligible']),3)
        cr.retire_synthetic(plan,paths[0],'op1');self.assertTrue((dest/'model.pt').exists());cr.inspect_final(dest)

    def test_historical_adoption_denied(self):
        self.root.mkdir(parents=True);(self.root/'step-old').mkdir()
        with self.assertRaises(ValueError):self.checkpoint(1)

    def test_duplicate_and_regressing_publication_denied(self):
        self.checkpoint(2)
        with self.assertRaises(ValueError):self.checkpoint(2)
        with self.assertRaises(ValueError):self.checkpoint(1)


if __name__=='__main__':unittest.main()
