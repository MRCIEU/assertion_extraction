"""Synthetic-only nested-budget, edge workload and restricted restoration tests."""
import copy,importlib.util,json,tempfile,unittest
from pathlib import Path
from schema_study.execution.resource_contract import ResourceError,digest
from schema_study.execution.encoder_validation_contract import family_cost,validate_authority,validate_attempt
from test_wpf0 import ReadinessTests
from test_formal_resource_workload_v2 import FormalClassificationWorkloadTests

class SubpackageTests(ReadinessTests):
    def test_family_budget_includes_parent_child_but_not_other_packages(self):
        parent=self.doc('parent.json',{'work_package_id':'WP-F0'})
        child=self.doc('child.json',{'work_package_id':'WP-F0C','parent_authority':parent})
        other=self.doc('other.json',{'work_package_id':'WP2A'})
        d={'entries':{},'phases':{},'entry_phases':{}}
        for i,(ref,state,actual,reserved) in enumerate([(parent,'pending',0,4800),(child,'settled',100,3600),(other,'settled',1220,7200),(child,'released',0,500)]):
            k=str(i);d['entries'][k]={'state':state,'actual_gpu_seconds':actual,'reserved_gpu_seconds':reserved};d['entry_phases'][k]=k;d['phases'][k]={'approval':{'delegated_work_package':ref}}
        self.assertEqual(family_cost(d,parent),4900)

    def test_subpackage_cannot_expand_parent_or_reset_authority(self):
        parent=self.doc('parent-real.json',self.grant);source=self.doc('confirmation.json',{'approved':True})
        grant={**self.grant,'version':'wpf0c-delegated-authority-v1','work_package_id':'WP-F0C','maximum_additional_gpu_seconds':3600,'parent_authority':parent,'specification':source}
        self.assertEqual(validate_authority(self.data,self.approval,grant,now=self.now),grant)
        bad={**grant,'maximum_additional_gpu_seconds':3601}
        with self.assertRaises(ResourceError):validate_authority(self.data,self.approval,bad,now=self.now)
        self.data['phases']['child']={'approval':{'delegated_work_package':self.doc('different.json',grant)}}
        with self.assertRaises(ResourceError):validate_authority(self.data,self.approval,grant,now=self.now)

class EdgeAccountingTests(FormalClassificationWorkloadTests):
    def test_profiling_forward_is_not_checkpoint_selection(self):
        self.descriptors[0]['readiness_workload']='WP-F0C';self.descriptors[0]['items'][-1]['role']='readiness_inference'
        u=self.compile()['workload']['units'][0]
        self.assertEqual((u['requests'],u['readiness_inference_requests'],u['development_selection_requests']),(1,1,0))
        self.descriptors[0].pop('readiness_workload')
        with self.assertRaises(ResourceError):self.compile()
    def test_explicit_two_example_E0_backward_only_is_counted(self):
        self.descriptors[0].update(training_steps=0,readiness_edge_backward_only=True)
        for item in self.descriptors[0]['items']:item['condition'].update(entity='E0',predicate='P0')
        unit=self.compile()['workload']['units'][0]
        self.assertEqual((unit['training_examples'],unit['training_steps'],unit['requests']),(2,0,1))
        self.descriptors[0].pop('readiness_edge_backward_only')
        with self.assertRaises(ResourceError):self.compile()

@unittest.skipUnless(importlib.util.find_spec('torch'),'Synthetic CPU Torch tests run in existing BP1 environment')
class RestrictedCheckpointTests(unittest.TestCase):
    def test_restricted_optimizer_rng_roundtrip_and_next_update(self):
        import torch
        from schema_study.extraction.joint_extraction import _save_checkpoint,_load_checkpoint,checkpoint_header,_seed,_capture_rng
        from schema_study.execution.model_validation import tensor_digest
        _seed(13,torch);m=torch.nn.Linear(2,1);opt=torch.optim.AdamW(m.parameters(),lr=.01);sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1)
        x=torch.tensor([[1.,2.]]);m(x).square().mean().backward();opt.step();sch.step();opt.zero_grad()
        with tempfile.TemporaryDirectory() as d:
            p=_save_checkpoint(Path(d),checkpoint_header('synthetic',1,0,16,11710,'order'),m,opt,sch,'C',torch,restricted_state=True)
            state=torch.load(p/'training_state.pt',weights_only=True);self.assertTrue(state['restricted_state'])
            rng=tensor_digest(_capture_rng(torch));m(x).square().mean().backward();opt.step();sch.step();opt.zero_grad();expected=tensor_digest(m.state_dict())
            other=torch.nn.Linear(2,1);oo=torch.optim.AdamW(other.parameters(),lr=.01);ss=torch.optim.lr_scheduler.LambdaLR(oo,lambda _:1)
            h=_load_checkpoint(p,'synthetic',11710,'order',other,oo,ss,'C',torch,restricted_state=True)
            self.assertEqual(h['cursor'],16);self.assertEqual(tensor_digest(_capture_rng(torch)),rng)
            other(x).square().mean().backward();oo.step();ss.step();self.assertEqual(tensor_digest(other.state_dict()),expected)

    def test_cross_window_all_mentions_and_joint_gradients(self):
        import torch,types
        from schema_study.models.joint_encoder import build_joint_encoder,joint_loss
        class Base(torch.nn.Module):
            def __init__(self):super().__init__();self.config=types.SimpleNamespace(hidden_size=2);self.embed=torch.nn.Embedding(20,2)
            def forward(self,input_ids,attention_mask):return types.SimpleNamespace(last_hidden_state=self.embed(input_ids))
        base=Base();model=build_joint_encoder(base,1,2,dropout=0)
        x={'windows':[{'input_ids':[0,1,2,3,0],'source_positions':[1,2,3],'source_start':0,'source_end':3},{'input_ids':[0,3,4,5,0],'source_positions':[1,2,3],'source_start':2,'source_end':5}],
           'schema_windows':[{'input_ids':[0,6,7,0],'source_positions':[1,2],'source_start':0,'source_end':2}],'source_token_count':5,'schema_token_count':2,'mentions_a':[[0],[4]],'mentions_b':[[3]]}
        out=model(x);loss=joint_loss(out,{'entity_a_type':'Entity','entity_b_type':'Entity','relations':[]},['Entity'],['r1','r2']);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(float(model.entity_head.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.predicate_head.weight.grad.abs().sum()),0)
        for token in (1,4,5,6,7):self.assertGreater(float(base.embed.weight.grad[token].abs().sum()),0)
        from schema_study.models.joint_encoder import label_targets
        self.assertEqual(label_targets({'entity_a_type':'Entity','entity_b_type':'Entity','relations':['r1','r2']},['Entity'],['r1','r2'])[2],[1.,1.])

if __name__=='__main__':unittest.main()
