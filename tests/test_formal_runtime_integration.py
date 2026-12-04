"""Synthetic integration tests: no model, tokenizer, CUDA or scheduler execution."""
import json,tempfile,unittest,sqlite3
from pathlib import Path
from unittest.mock import patch
from schema_study.preservation.prediction_storage import IncrementalPredictionStore,iter_incremental,incremental_snapshot
from schema_study.extraction.joint_extraction import snapshot_predictions
from schema_study.extraction_evaluation.joint_scoring import read_predictions
from schema_study.preservation.checkpoint_retention import atomic,digest
from schema_study.execution.accepted_runtime import install_training_repairs

class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name);self.store=IncrementalPredictionStore(self.root/'a','synthetic')
    def tearDown(self):self.t.cleanup()
    def test_lossless_duplicate_and_reader(self):
        self.store.put('x',{'raw_output':'a\nβ','status':'parse_error','generated_token_ids':[1,2]})
        self.assertTrue(self.store.contains('x'))
        self.assertEqual(list(iter_incremental(self.root/'a')),list(read_predictions(self.root/'a')))
        with self.assertRaises(ValueError):self.store.put('x',{})
        self.assertEqual(len(list((self.root/'a').glob('*.json'))),1)
    def test_resume_preserves_failure_and_exact_bytes(self):
        self.store.put('x',{'status':'runtime_failure'});self.store.put('y',{'status':'valid_negative'})
        snap=self.root/'snapshot';atomic(snap,snapshot_predictions(self.root/'a'))
        b=IncrementalPredictionStore(self.root/'b','synthetic')
        b.import_resume({'root':str(self.root/'a'),'manifest':{'path':str(snap),'sha256':digest(snap)}})
        self.assertEqual(list(iter_incremental(self.root/'a')),list(iter_incremental(self.root/'b')))
        self.assertEqual(incremental_snapshot(self.root/'a')['files'],incremental_snapshot(self.root/'b')['files'])
    def test_committed_prefix_survives_process_reopen(self):
        self.store.put('x',{'raw_output':'complete'})
        reopened=IncrementalPredictionStore(self.root/'a','synthetic');self.assertTrue(reopened.contains('x'))
        with self.assertRaises(RuntimeError):
            with reopened.connect() as db:
                db.execute("DELETE FROM records");raise RuntimeError('synthetic interruption')
        self.assertEqual(len(list(iter_incremental(self.root/'a'))),1)
    def test_tamper_detected(self):
        self.store.put('x',{})
        with self.store.connect() as db:db.execute("UPDATE records SET raw=?",(b'{}',))
        with self.assertRaises(ValueError):list(iter_incremental(self.root/'a'))
    def test_wrong_binding(self):
        with self.assertRaises(ValueError):IncrementalPredictionStore(self.root/'a','different')
    def test_partition_union_and_wrong_membership(self):
        from schema_study.execution.accepted_runtime import partition_rows
        from schema_study.design.joint_contract import identity
        rows=[{'candidate_id':str(i),'example_id':'e'+str(i)} for i in range(30)]
        seen=[]
        for index in range(3):
            ids=[r['example_id'] for r in rows if int(identity(r['candidate_id']),16)%3==index]
            part={'method':'candidate-sha256-mod-v1','count':3,'index':index,'expected_records':len(ids),'expected_ids_sha256':identity(ids)}
            seen+=list(partition_rows(rows,part))
            part['expected_records']+=1
            with self.assertRaises(ValueError):list(partition_rows(rows,part))
        self.assertEqual(sorted(r['example_id'] for r in seen),sorted(r['example_id'] for r in rows))
    def test_production_retirement_cannot_use_policy_alone(self):
        from schema_study.preservation.checkpoint_retention import retire_approved
        policy=self.root/'policy.json';atomic(policy,{'implementation_and_preparation_accepted':True})
        with self.assertRaises(ValueError):
            retire_approved({'root':str(self.root),'binding':'synthetic','plan_sha256':'fixed'},self.root/'step-1',{'path':str(policy),'sha256':digest(policy)})
    def test_partition_merge_rejects_missing_and_duplicate(self):
        from schema_study.execution.accepted_runtime import merge_partition_records
        self.store.put('x',{'status':'runtime_failure'})
        with self.assertRaises(ValueError):merge_partition_records([self.root/'a'],['x','y'])
        with self.assertRaises(ValueError):merge_partition_records([self.root/'a',self.root/'a'],['x'])
        self.assertEqual(merge_partition_records([self.root/'a'],['x'])[0]['status'],'runtime_failure')
    def test_repairs_reject_wrong_group_without_importing_model(self):
        with self.assertRaises(ValueError):install_training_repairs(None,{'scientific':{'group':'C'},'runtime':{'attention_policy':'e5-fp32-efficient-sdpa-v1'}},self.root)
    def test_attention_restored_if_storage_install_fails(self):
        cfg={'scientific':{'group':'B'},'runtime':{'attention_policy':'e5-fp32-efficient-sdpa-v1','activation_policy':'e5-checkpoint-input-cpu-v1'}}
        with patch('schema_study.execution.attention_memory.install') as attention,patch('schema_study.execution.checkpoint_input_storage.install',side_effect=ValueError('fixture')):
            with self.assertRaises(ValueError):install_training_repairs(None,cfg,self.root)
            attention.return_value.assert_called_once_with()

if __name__=='__main__':unittest.main()
