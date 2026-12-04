"""Synthetic tensor semantics, storage lifetime and explicit fifth-attempt scope."""
import copy,functools,gc,importlib.util,types,unittest,weakref
from unittest.mock import patch
from schema_study.execution.resource_contract import ResourceError
from schema_study.execution.checkpoint_input_storage import InputStorage,POLICY
from schema_study.execution.attention_recovery_contract import validate_extension,subset_workload


class ScopeTests(unittest.TestCase):
    def test_fifth_attempt_requires_exact_cpu_storage_confirmation(self):
        grant={'ledger_path':'ledger','project_id':'project','project_ceiling':21600,'maximum_additional_gpu_seconds':10800,'valid_until':'2026-12-06T09:28:00+00:00'}
        a={'delegated_work_package':'original','delegated_workload':'B','attention_recovery_extension':'extension'}
        unit={'unit_id':'e5','conditions':[{'dataset':'biored','split':'train','setting':'sft_train','entity':'E5','predicate':'P3'}],'identity':{'repository_commit':'old'},'training_steps':3,'training_examples':48,'requests':0,'items':[{'frozen':'identity'}]};original={'units':[{},unit],'conditions':[]}
        ext={'version':'e5-cpu-storage-recovery-authority-v1','state':'approved','authority':'synthetic','parent_authority':'original','ledger_path':'ledger','project_id':'project','project_ceiling':21600,'package_ceiling':10800,'valid_from':'2026-12-04T00:00:00+00:00','valid_until':grant['valid_until'],'selected_case_indices':[1],'attention_policy':'e5-fp32-efficient-sdpa-v1','activation_policy':POLICY,'maximum_new_gpu_seconds':3600,'maximum_attempts_for_B':5,'confirmation':'confirmation','approved_proposal':'request','original_manifest':'manifest','previous_manifest':'previous'}
        confirmation={'approved':True,'statement':'synthetic explicit fifth attempt','condition':'E5/P3','maximum_gpu_seconds':3600,'activation_policy':POLICY,'unchanged':['cumulative_budget','scientific_inputs','acceptance_criteria','expiry']}
        docs={'extension':ext,'confirmation':confirmation,'request':{'recommendation':{'candidate_resources':{'maximum_gpu_seconds':3600,'gres':'gpu:rtx_3090:1','cpus':4,'host_memory_gib':32}},'accounting_unchanged':{'expiry':grant['valid_until']}},'manifest':{'role':'B','execution_id':'third','readiness_refs':{'approval':'oldapproval','workload':'work'}},'previous':{'execution_id':'fourth','selected_case_indices':[1],'attention_policy':'e5-fp32-efficient-sdpa-v1','readiness_refs':{'approval':'oldapproval'}},'oldapproval':{'delegated_work_package':'original'},'work':original}
        q={'identity':{'repository_commit':'new'},'retry_of':['first','second','third','fourth'],'walltime_seconds':3600,'gpus':1,'requests':0,'training_steps':3,'training_examples':48,'unit_ids':['e5']}
        work=subset_workload(original,'new')
        def check(prior=None):
            with patch('schema_study.execution.attention_recovery_contract.bound_document',side_effect=docs.__getitem__):
                return validate_extension(a,grant,q,work,q['retry_of'] if prior is None else prior,now='2026-12-04T05:00:00+00:00')
        self.assertEqual(check(),5)
        with self.assertRaises(ResourceError):check(q['retry_of']+['fifth'])
        confirmation.pop('activation_policy')
        with self.assertRaises(ResourceError):check()
        confirmation['activation_policy']=POLICY;work['units'][0]['training_examples']=49
        with self.assertRaises(ResourceError):check()


@unittest.skipUnless(importlib.util.find_spec('torch'),'Existing BP1 CPU environment required')
class StorageTests(unittest.TestCase):
    def equal(self,a,b):
        import torch
        if torch.is_tensor(a):self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for k in a:self.equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.equal(x,y)
        else:self.assertEqual(a,b)

    def test_exact_loss_gradients_optimizer_and_rng_with_dropout(self):
        import torch
        from torch.utils.checkpoint import checkpoint
        def run(offload):
            torch.manual_seed(13)
            layers=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(8,8),torch.nn.Dropout(.05),torch.nn.SiLU()) for _ in range(4)])
            opt=torch.optim.AdamW(layers.parameters(),lr=.001);store=InputStorage();records=[]
            original=functools.partial(checkpoint,use_reentrant=False,preserve_rng_state=True)
            for step in range(2):
                opt.zero_grad();losses=[]
                for n in range(3):
                    x=torch.randn(1,11,8)
                    for i,layer in enumerate(layers):
                        x=store.checkpoint(original,layer,x,layer=i) if offload else original(layer,x)
                    loss=x.square().mean();losses.append(loss.detach().clone());(loss/3).backward()
                    del x,loss;gc.collect()
                    if offload:self.assertEqual(store.live_bytes,0)
                gradients=[p.grad.clone() for p in layers.parameters()];opt.step()
                records.append((losses,gradients,copy.deepcopy(opt.state_dict()),copy.deepcopy(layers.state_dict()),torch.get_rng_state().clone()))
            return records,store
        baseline,_=run(False);candidate,store=run(True);self.equal(baseline,candidate)
        self.assertEqual(store.packed_count,24);self.assertEqual(store.restored_count,24)
        self.assertEqual(store.peak_bytes,4*11*8*4)

    def test_no_original_input_reference_and_only_boundary_is_saved(self):
        import torch
        from torch.utils.checkpoint import checkpoint
        weight=torch.randn(8,8,requires_grad=True);leaf=torch.randn(1,11,8,requires_grad=True)
        hidden=leaf+1;ref=weakref.ref(hidden);store=InputStorage()
        y=store.checkpoint(functools.partial(checkpoint,use_reentrant=False),lambda x:(x@weight).sin(),hidden,layer=0)
        del hidden;gc.collect();self.assertIsNone(ref())
        self.assertEqual(store.packed_count,1)
        y.sum().backward();del y;gc.collect();self.assertEqual(store.live_bytes,0)

    def test_rejects_precision_layout_and_host_bound_changes(self):
        import torch
        from torch.utils.checkpoint import checkpoint
        x=torch.randn(1,11,8);original=functools.partial(checkpoint,use_reentrant=False)
        for bad in (x.bfloat16(),x.transpose(1,2)):
            with self.assertRaises(ResourceError):InputStorage().checkpoint(original,lambda v:v.sin(),bad,layer=0)
        with self.assertRaises(ResourceError):InputStorage(maximum_bytes=1).checkpoint(original,lambda v:v.sin(),x,layer=0)

    def test_actual_transformers_checkpoint_binding_without_model_execution(self):
        import torch,tempfile
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
        from torch.utils.checkpoint import checkpoint
        from schema_study.execution.checkpoint_input_storage import install
        cfg=Qwen3Config(hidden_size=8,intermediate_size=16,num_hidden_layers=36,num_attention_heads=2,num_key_value_heads=1,head_dim=4)
        layers=[Qwen3DecoderLayer(cfg,i) for i in range(36)]
        for layer in layers:
            layer.gradient_checkpointing=True;layer._gradient_checkpointing_func=functools.partial(checkpoint,use_reentrant=False)
        with tempfile.TemporaryDirectory() as d:
            store=install(types.SimpleNamespace(modules=lambda:iter(layers)),d)
            with self.assertRaises(ResourceError):layers[0]._gradient_checkpointing_func(lambda x:x,torch.ones(1,11,8))
            self.assertEqual(store.packed_count,0)

if __name__=='__main__':unittest.main()
