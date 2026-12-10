"""Synthetic model-free regression across generation, durable output and timing."""
import importlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from schema_study.execution.bp1_smoke import execute_backend

class SourceObservationTests(unittest.TestCase):
 def run_backend(self,rows):
  fake_cuda=SimpleNamespace(manual_seed_all=lambda _:None,reset_peak_memory_stats=lambda:None,synchronize=lambda:None,max_memory_allocated=lambda:0,max_memory_reserved=lambda:0)
  fake_torch=SimpleNamespace(manual_seed=lambda _:None,cuda=fake_cuda)
  model=SimpleNamespace(eval=lambda:None);tokenizer=SimpleNamespace(encode=lambda *a,**kw:[1])
  binding=SimpleNamespace(load_assets=lambda **kw:(model,tokenizer),classify_output=lambda *a,**kw:{'format_valid':True,'category_valid':False,'status':'synthetic_complete','prediction':{'synthetic':True}},prediction_metadata=lambda r:{'request_id':r['request_id'],'synthetic':True})
  plan={'mode':'inference','limits':{'max_requests':len(rows),'max_new_tokens':2048,'max_sequence_tokens':2049,'max_total_input_tokens':len(rows),'micro_batch_size':1}}
  def generate(*args):return [{'raw':'synthetic','prompt_tokens':1,'completion_tokens':1,'finish_reason':'eos','generated_ids':[2]}]
  production=importlib.import_module('schema_study.extraction.production_inference')
  observation=importlib.import_module('schema_study.execution.smoke_observation')
  importlib.import_module('schema_study.extraction.prepared_qwen')
  with tempfile.TemporaryDirectory() as t,patch.dict('sys.modules',{'torch':fake_torch}),patch.object(observation,'gpu_process_memory',return_value={}),patch.object(production,'transformers_generate',side_effect=generate) as generated:
   out=Path(t);metrics=execute_backend(plan,rows,binding,out)
   records=[json.loads(x) for x in (out/'predictions.PRIVATE.jsonl').read_text().splitlines()]
   timings=[json.loads(x) for x in (out/'request_timing.PRIVATE.jsonl').read_text().splitlines()]
   self.assertEqual(len(records),len(rows));self.assertEqual(len(timings),len(rows));self.assertEqual(generated.call_count,len(rows));self.assertEqual(metrics['requests'],len(rows))
   return timings
 def test_both_source_methods_complete_multiple_requests_without_condition(self):
  for method in ('localisation','decomposition','indexed_source','explicit_source'):
   rows=[{'request_id':str(i),'method':method,'semantic_request':{'synthetic':True},'prompt':'synthetic','input_tokens':1} for i in range(2)]
   times=self.run_backend(rows)
   self.assertEqual([x['method'] for x in times],[method,method]);self.assertTrue(all('condition' not in x for x in times))
 def test_extraction_condition_is_preserved(self):
  times=self.run_backend([{'request_id':'synthetic','condition':'E2/P3','prompt':'synthetic','input_tokens':1}]);self.assertEqual(times[0]['condition'],'E2/P3')
 def test_bad_metadata_stops_before_model_loading(self):
  from schema_study.execution.bp1_smoke import timing_identity
  with self.assertRaises(ValueError):timing_identity({'request_id':'synthetic','semantic_request':{},'method':'unknown'})

if __name__=='__main__':unittest.main()
