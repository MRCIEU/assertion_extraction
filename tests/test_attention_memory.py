"""Synthetic-only FP32 attention semantics and strict recovery scope checks."""
import copy,importlib.util,types,unittest
from unittest.mock import patch
from schema_study.execution.resource_contract import ResourceError
from schema_study.execution.attention_recovery_contract import subset_workload,validate_extension

class SubsetTests(unittest.TestCase):
    def setUp(self):
        self.unit={'unit_id':'e5','conditions':[{'dataset':'biored','split':'train','setting':'sft_train','entity':'E5','predicate':'P3'}],'identity':{'repository_commit':'old'},'training_steps':3,'training_examples':48,'requests':0,'items':[{'frozen':'token-hash'}]}
        self.work={'units':[{'unit_id':'e0'},self.unit],'conditions':[]}
    def test_only_original_e5_is_selected_and_source_rebound(self):
        before=copy.deepcopy(self.work);out=subset_workload(self.work,'new')
        self.assertEqual(len(out['units']),1);self.assertEqual(out['units'][0]['items'],self.unit['items']);self.assertEqual(out['units'][0]['identity']['repository_commit'],'new');self.assertEqual(self.work,before)
    def test_extra_presentations_or_different_condition_rejected(self):
        self.unit['training_examples']=49
        with self.assertRaises(ResourceError):subset_workload(self.work,'new')
        self.unit['training_examples']=48;self.unit['conditions'][0]['entity']='E0'
        with self.assertRaises(ResourceError):subset_workload(self.work,'new')
    def test_explicit_one_fourth_attempt_only(self):
        grant={'ledger_path':'ledger','project_id':'project','project_ceiling':21600,'maximum_additional_gpu_seconds':10800,'valid_until':'2026-12-06T09:28:00+00:00'}
        approval={'delegated_work_package':'original','delegated_workload':'B','attention_recovery_extension':'extension'}
        confirmation={'approved':True,'statement':'explicit synthetic approval','condition':'E5/P3','maximum_gpu_seconds':3600,'unchanged':['cumulative_budget','scientific_inputs','acceptance_criteria','expiry']}
        ext={'version':'e5-attention-recovery-authority-v1','state':'approved','authority':'synthetic','parent_authority':'original','ledger_path':'ledger','project_id':'project','project_ceiling':21600,'package_ceiling':10800,'valid_from':'2026-12-04T00:00:00+00:00','valid_until':grant['valid_until'],'selected_case_indices':[1],'attention_policy':'e5-fp32-efficient-sdpa-v1','maximum_new_gpu_seconds':3600,'maximum_attempts_for_B':4,'confirmation':'confirmation','approved_proposal':'request','original_manifest':'manifest'}
        docs={'extension':ext,'confirmation':confirmation,'request':{'resources':{'maximum_gpu_seconds':3600,'gres':'gpu:rtx_3090:1'},'expiry':grant['valid_until']},'manifest':{'role':'B','execution_id':'third','readiness_refs':{'approval':'oldapproval','workload':'work'}},'oldapproval':{'delegated_work_package':'original'},'work':self.work}
        q={'identity':{'repository_commit':'new'},'retry_of':['first','second','third'],'walltime_seconds':3600,'gpus':1,'requests':0,'training_steps':3,'training_examples':48,'unit_ids':['e5']};work=subset_workload(self.work,'new')
        def check(prior):
            with patch('schema_study.execution.attention_recovery_contract.bound_document',side_effect=docs.__getitem__):return validate_extension(approval,grant,q,work,prior,now='2026-12-04T01:00:00+00:00')
        self.assertEqual(check(q['retry_of']),4)
        with self.assertRaises(ResourceError):check(['first','second','third','fourth'])
        confirmation['approved']=False
        with self.assertRaises(ResourceError):check(q['retry_of'])
        confirmation['approved']=True;ext['selected_case_indices']=[0,1]
        with self.assertRaises(ResourceError):check(q['retry_of'])

@unittest.skipUnless(importlib.util.find_spec('torch'),'CPU tensor tests run in existing BP1 environment')
class AttentionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch=torch;torch.manual_seed(13)
        self.inputs=[torch.randn(1,h,7,128,requires_grad=True) for h in (32,8,8)]
        self.module=types.SimpleNamespace(num_key_value_groups=4,is_causal=True)
    def test_causal_output_and_gradients_exact_under_same_math_kernel(self):
        from schema_study.execution.attention_memory import prepare_attention
        from torch.nn.attention import sdpa_kernel,SDPBackend
        t=self.torch;q,k,v=self.inputs;qq,kk,vv,options=prepare_attention(self.module,q,k,v,None,scaling=.125)
        self.assertEqual(kk.shape[1],32);self.assertEqual(kk.dtype,t.float32);self.assertFalse(options['enable_gqa'])
        with sdpa_kernel([SDPBackend.MATH]):
            a=t.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,scale=.125,enable_gqa=True)
            ga=t.autograd.grad(a.square().sum(),self.inputs)
            b=t.nn.functional.scaled_dot_product_attention(qq,kk,vv,**options)
            gb=t.autograd.grad(b.square().sum(),self.inputs)
        self.assertTrue(t.equal(a,b));self.assertTrue(all(t.equal(x,y) for x,y in zip(ga,gb)))
    def test_no_dtype_mask_dropout_or_causality_changes(self):
        from schema_study.execution.attention_memory import prepare_attention
        t=self.torch
        for kwargs in ({'dropout':.1},{'is_causal':False},{'output_attentions':True},{'sliding_window':8}):
            with self.assertRaises(ResourceError):prepare_attention(self.module,*self.inputs,None,**kwargs)
        with self.assertRaises(ResourceError):prepare_attention(self.module,*[x.bfloat16() for x in self.inputs],None)
        with self.assertRaises(ResourceError):prepare_attention(self.module,*self.inputs,t.ones(1,1,7,7,dtype=t.bool))
    def test_actual_installed_registry_binding_restores_without_model_execution(self):
        from schema_study.execution.attention_memory import install
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        import tempfile
        old=ALL_ATTENTION_FUNCTIONS['sdpa']
        with tempfile.TemporaryDirectory() as d:
            close=install(types.SimpleNamespace(config=types.SimpleNamespace(_attn_implementation='sdpa')),d)
            self.assertIsNot(ALL_ATTENTION_FUNCTIONS['sdpa'],old)
            try:
                with self.assertRaises(ResourceError):ALL_ATTENTION_FUNCTIONS['sdpa'](self.module,*self.inputs,None)
            finally:close()
        self.assertIs(ALL_ATTENTION_FUNCTIONS['sdpa'],old)

if __name__=='__main__':unittest.main()
