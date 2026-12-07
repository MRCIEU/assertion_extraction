"""Synthetic fixtures: durable batching does not repeat scientific outputs."""
import json,tempfile,unittest
from pathlib import Path
from schema_study.extraction.formal_batching import pending_batches,execute_pending_batches

class Store:
    def __init__(self):self.records={};self.fail=None
    def contains(self,x):return x in self.records
    def put(self,x,r):
        if x==self.fail:raise OSError('synthetic persistence interruption')
        if x in self.records:raise ValueError('duplicate')
        self.records[x]=r

def rows(n=5):return [dict(example_id=str(i),dataset='synthetic',split='dev',condition_id='fixed') for i in range(n)]
class BatchTests(unittest.TestCase):
    def run_batches(self,root,store,generate=None,budget=None):
        def default(ts):return [dict(request_id=x['request_id'],generated_ids=[9]) for x in ts]
        return execute_pending_batches(rows(),store,prepare=lambda r:dict(request_id=r['example_id'],input_ids=[1,2]),
            generate=generate or default,make_record=lambda *a:{'status':'invalid'},before_batch=lambda:{'authorised':True},
            budget=budget,output=root,mode={'mode':'pretokenised_batch2','acceptance_sha256':'synthetic'})
    def test_odd_and_skip_valid_and_invalid(self):
        s=Store();s.records={'0':{'status':'invalid'},'2':{'status':'valid_negative'}}
        before=dict(s.records)
        with tempfile.TemporaryDirectory() as d:
            v=self.run_batches(d,s);self.assertEqual(v['new_predictions'],3);self.assertEqual(v['batches'],2)
            self.assertEqual([json.loads(x)['batch_size'] for x in (Path(d)/'batch_runtime.PRIVATE.jsonl').read_text().splitlines()],[2,1])
        for k in before:self.assertEqual(s.records[k],before[k])
    def test_partial_commit_resume_only_missing(self):
        s=Store();s.fail='1'
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(OSError):self.run_batches(d,s)
            self.assertEqual(set(s.records),{'0'});self.assertEqual(len(list((Path(d)/'technical_failures').glob('*.json'))),1)
            s.fail=None;v=self.run_batches(d,s);self.assertEqual(v['new_predictions'],4);self.assertEqual(len(s.records),5)
    def test_generation_failure_is_not_prediction_or_retry(self):
        s=Store();calls=[]
        def bad(ts):calls.append(ts);raise RuntimeError('synthetic failure')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):self.run_batches(d,s,bad)
        self.assertEqual(len(calls),1);self.assertFalse(s.records)
    def test_wrong_order_rejected_before_commit(self):
        with tempfile.TemporaryDirectory() as d:
            s=Store()
            with self.assertRaises(ValueError):self.run_batches(d,s,lambda ts:[dict(request_id=x['request_id'],generated_ids=[]) for x in reversed(ts)])
            self.assertFalse(s.records)
    def test_safe_exit_and_completed_resume(self):
        class Budget:
            def can_start(self,*a):return False
        with tempfile.TemporaryDirectory() as d:
            s=Store();self.assertFalse(self.run_batches(d,s,budget=Budget())['complete']);self.assertFalse(s.records)
            s.records={r['example_id']:{} for r in rows()};self.assertTrue(self.run_batches(d,s)['complete'])
    def test_mixed_duplicate_empty_rejected(self):
        bad=rows();bad[-1]['dataset']='other'
        for r in ([],rows()+rows(),bad):
            with self.assertRaises(ValueError):list(pending_batches(r,lambda _:False))
if __name__=='__main__':unittest.main()
