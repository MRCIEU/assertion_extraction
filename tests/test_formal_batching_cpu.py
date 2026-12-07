"""Synthetic CPU model exercises the actual formal evaluator and durable store."""
import contextlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from schema_study.extraction.joint_extraction import _evaluate_unlocked,condition_identity
from schema_study.extraction.efficiency_preparation import token_identity
from schema_study.preservation.prediction_storage import iter_incremental

class Integration(unittest.TestCase):
 def test_real_dispatch_and_odd_batch(self):
  class Model(torch.nn.Module):
   device=torch.device('cpu')
   def generate(self,input_ids,attention_mask,**kwargs):
    self.sizes.append(len(input_ids));return torch.cat([input_ids,torch.tensor([[9,2]]*len(input_ids))],dim=1)
  model=Model().eval();model.sizes=[];tok=types.SimpleNamespace(pad_token_id=0,eos_token_id=2,decode=lambda *a,**kw:'{}')
  cfg={'scientific':{'group':'B','revision':'synthetic','generation':{'do_sample':False}},'runtime':{'max_new_tokens':384,'max_context_tokens':1024,'max_batched_tokens':1024,'prediction_storage':'incremental-lossless-v1'}}
  co={'group':'B','condition_id':'synthetic'}
  rs=[dict(example_id=str(i),dataset='biored',split='dev',condition_id='synthetic',document_id='synthetic-doc',candidate_id=str(i),messages=[i],entity_labels=['e'],predicate_labels=['p']) for i in range(3)]
  class Gate:
   plan={'qwen_inference_reuse':{'mode':'pretokenised_batch2'}}
   refs={'workload':{'units':[{'items':[dict(item_id=str(i),input_tokens=i+2,input_sha256=token_identity([7]*(i+2))) for i in range(3)]}]}}
   def __call__(self,*a):return dict(authorised=True,allocation_verified=True,reservation_id='synthetic',identity_sha256='synthetic')
  with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
   p=Path(d);checkpoint=p/'checkpoint';checkpoint.mkdir();(checkpoint/'header.json').write_text(json.dumps({'binding':condition_identity(co,cfg,'synthetic-data')}))
   for name in ('synchronize','reset_peak_memory_stats'):stack.enter_context(patch.object(torch.cuda,name,return_value=None))
   for name in ('max_memory_allocated','max_memory_reserved'):stack.enter_context(patch.object(torch.cuda,name,return_value=0))
   stack.enter_context(patch.object(torch.cuda,'get_device_name',return_value='synthetic'))
   stack.enter_context(patch('schema_study.extraction.joint_extraction.validate_configuration'))
   stack.enter_context(patch('schema_study.extraction.joint_extraction._verify_checkpoint'))
   stack.enter_context(patch('schema_study.extraction.joint_extraction.load_runtime',return_value=(model,tok)))
   stack.enter_context(patch('schema_study.extraction.formal_batching.validate_receipt',return_value={'mode':'pretokenised_batch2','acceptance_sha256':'synthetic'}))
   stack.enter_context(patch('schema_study.extraction.prepared_qwen.render_tokens',side_effect=lambda t,m:{'input_ids':[7]*(m[0]+2)}))
   v=_evaluate_unlocked(co,cfg,{},rs,p/'outputs',Gate(),data_identity='synthetic-data',checkpoint=checkpoint)
   self.assertEqual(v['expected_examples'],3);self.assertEqual(model.sizes,[2,1]);actual=list(iter_incremental(p/'outputs'));self.assertEqual(len(actual),3)
   self.assertTrue(all(x['generated_token_ids']==[9,2] and x['data_identity']=='synthetic-data' for x in actual))
   self.assertTrue(all(x['status']=='invalid_label_or_shape' for x in actual));self.assertFalse(v['scientific_result_accepted'])
if __name__=='__main__':unittest.main()
