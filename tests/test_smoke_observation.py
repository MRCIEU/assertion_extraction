"""Synthetic permission, accounting and reporting checks; no GPU or neural model."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from schema_study.execution.smoke_observation import require_permissions,SmokeObservation,expected_lora_parameters,inference_accounting_gate

class ObservationTests(unittest.TestCase):
    def test_both_permissions_are_required_for_exact_execution(self):
        a={'scheduler':{'account':'synthetic'},'specific_smoke_authorisation':{'confirmed':True,'execution_ids':['synthetic-run'],'evidence':'synthetic-test-only'},'resource_use_permission':{'confirmed':True,'account':'synthetic','evidence':'synthetic-test-only'}}
        require_permissions(a,'synthetic-run')
        for key in ('specific_smoke_authorisation','resource_use_permission'):
            with self.assertRaises(ValueError):require_permissions({**a,key:{'confirmed':False}},'synthetic-run')
        with self.assertRaises(ValueError):require_permissions(a,'different-run')
        with self.assertRaises(ValueError):require_permissions({**a,'resource_use_permission':{**a['resource_use_permission'],'account':'wrong'}},'synthetic-run')

    def test_failure_preserves_exact_stage(self):
        with tempfile.TemporaryDirectory() as d:
            o=SmokeObservation(d);o.stage('synthetic_loading')
            try:raise RuntimeError('synthetic failure')
            except RuntimeError as exc:o.failure(exc)
            record=json.loads((Path(d)/'runtime.PRIVATE.json').read_text())
            self.assertFalse(record['complete']);self.assertEqual(record['stage'],'synthetic_loading');self.assertTrue(record['failed'])

    def test_inference_success_is_not_accounting_success(self):
        runtime={'complete':True,'failed':False,'job_id':'123'};metrics={'requests':8}
        state={'blocked':[],'open_allocations':0,'states':{'settled':1},'remaining_gpu_seconds':2700}
        alloc={'job_id':'123','state':'COMPLETED','requested_gpus':1,'allocated_gpus':1}
        inference_accounting_gate(runtime,metrics,state,alloc)
        for change in ({'blocked':['delayed']},{'open_allocations':1},{'remaining_gpu_seconds':2699}):
            with self.assertRaises(ValueError):inference_accounting_gate(runtime,metrics,{**state,**change},alloc)
        for change in ({'state':'TIMEOUT'},{'allocated_gpus':2},{'job_id':'wrong'}):
            with self.assertRaises(ValueError):inference_accounting_gate(runtime,metrics,state,{**alloc,**change})
        with self.assertRaises(ValueError):inference_accounting_gate(runtime,{'requests':7},state,alloc)

    def test_parameter_formula_uses_grouped_query_dimensions(self):
        c=SimpleNamespace(hidden_size=12,num_attention_heads=3,num_key_value_heads=1,head_dim=4,intermediate_size=24,num_hidden_layers=2)
        self.assertEqual(expected_lora_parameters(c,rank=2),2*2*(24+16+16+24+36+36+36))
