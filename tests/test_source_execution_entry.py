"""CPU-only real entry/adapter/generation orchestration; all neural/site actions mocked."""
import contextlib,copy,json,tempfile,unittest,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
from test_explicit_source import ExplicitSourceTests
from schema_study.execution import bp1_runtime
from schema_study.execution.runtime_binding import IntegratedBinding
from schema_study.semantics.semantic_runtime import SemanticBinding,verify_results
from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.execution.bp1_execution import digest

class SourceEntryTests(unittest.TestCase):
 def run_entry(self,changed_tokens=False):
  f=ExplicitSourceTests();f.setUp();q=f.q;q.update(input_tokens=1,input_ids_sha256=stable_hash([1]))
  if changed_tokens:q['input_ids_sha256']='0'*64
  fake_cuda=SimpleNamespace(manual_seed_all=lambda _:None,reset_peak_memory_stats=lambda:None,synchronize=lambda:None,max_memory_allocated=lambda:0,max_memory_reserved=lambda:0,is_initialized=lambda:False)
  fake_torch=SimpleNamespace(manual_seed=lambda _:None,cuda=fake_cuda)
  loader=Mock(return_value=(SimpleNamespace(eval=lambda:None),SimpleNamespace(encode=lambda *a,**k:[1])))
  generated=Mock(return_value=[{'raw':json.dumps(f.v),'prompt_tokens':1,'completion_tokens':1,'finish_reason':'eos','generated_ids':[2]}])
  with tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as stack:
   p=Path(tmp);out=p/'out';rows=p/'requests.json';rows.write_text(json.dumps([q]));accept=p/'accepted.json';accept.write_text(json.dumps({'complete':True,'files':{rows.name:digest(rows)}}))
   task={'version':'semantic-task-v1','method':'explicit_source','protocol':q['protocol'],'population_id':'synthetic','rows':{'path':str(rows),'sha256':digest(rows)},'source_acceptance':{'path':str(accept),'sha256':digest(accept)}}
   plan={'mode':'inference','python':sys.executable,'output_dir':str(out),'execution_id':'synthetic-execution','resources':{'gpus':0},'limits':{'max_requests':1,'max_new_tokens':2048,'max_sequence_tokens':2049,'max_total_input_tokens':1,'micro_batch_size':1},'decoding':{'temperature':0,'max_new_tokens':2048,'enable_thinking':False}}
   refs={'task':task,'model':{'synthetic':True},'tokenizer':{'identity':'synthetic'},'environment':{'scheduler_executables':{'scontrol':'/synthetic/scontrol'}}}
   manifest=p/'plan.json';manifest.write_text(json.dumps(plan))
   def init(binding,plan_arg,refs_arg):
    self.assertIsInstance(binding,SemanticBinding);binding.plan=plan_arg;binding.refs=refs_arg;binding.task=task;binding.tokenizer=None;binding.schema={'schema_id':'not_applicable_pair_semantics','predicate_source_sha256':'not_applicable_pair_semantics'}
    binding.claimed=binding.assets_validated=binding.allocation_validated=True
    binding.proposal={'unit_ids':['synthetic-unit'],'identity':binding.expected_identity()}
    binding.workload={'units':[{'unit_id':'synthetic-unit','items':[{'item_id':q['cache_key'],'input_sha256':q['input_ids_sha256'],'input_tokens':1,'target_tokens':0,'output_tokens_max':2048,'condition':{'setting':'zero_shot','split':'test','entity':'not_applicable','predicate':'not_applicable','dataset':'biored'}}]}]}
   for target,value in [('schema_study.execution.bp1_runtime.manifest_check',None),('schema_study.execution.bp1_runtime.file_checks',refs),('schema_study.execution.bp1_runtime.subprocess.check_output','TimeLimit=00:20:00 RunTime=00:00:00'),('schema_study.execution.bp1_runtime.signal.signal',None),('schema_study.execution.smoke_observation.gpu_process_memory',{})]:stack.enter_context(patch(target,return_value=value))
   stack.enter_context(patch.object(IntegratedBinding,'__init__',init))
   for name in ('validate_environment','validate_assets','validate_allocation'):stack.enter_context(patch.object(IntegratedBinding,name,return_value=None))
   stack.enter_context(patch.object(IntegratedBinding,'claim_existing_reservation',return_value=contextlib.nullcontext()))
   stack.enter_context(patch.object(IntegratedBinding,'load_assets',loader))
   stack.enter_context(patch('schema_study.extraction.prepared_qwen.render_tokens',return_value={'input_ids':[1],'prompt_tokens':1,'rendered_prompt':'synthetic'}))
   stack.enter_context(patch('schema_study.extraction.production_inference.transformers_generate',generated))
   stack.enter_context(patch.dict(sys.modules,{'torch':fake_torch}))
   stack.enter_context(patch.dict('os.environ',{'SLURM_JOB_ID':'123'}))
   stack.enter_context(patch.object(sys,'argv',['runtime','inference',str(manifest)]))
   if changed_tokens:
    with self.assertRaises(ValueError):bp1_runtime.main()
    loader.assert_not_called();generated.assert_not_called();return
   bp1_runtime.main();loader.assert_called_once();generated.assert_called_once()
   receipt=json.loads((out/'semantic_results.PRIVATE.json').read_text());verify_results(out,receipt['execution']);self.assertTrue(receipt['complete']);self.assertEqual(receipt['results'][0]['status'],'located');self.assertFalse(receipt['correctness_validated'])
   timing=json.loads((out/'request_timing.PRIVATE.jsonl').read_text());self.assertEqual(timing['method'],'explicit_source');self.assertNotIn('condition',timing)
   self.assertTrue(json.loads((out/'runtime.PRIVATE.json').read_text())['complete'])
 def test_explicit_source_full_entry(self):self.run_entry()
 def test_changed_tokens_rejected_before_generation_entry(self):self.run_entry(changed_tokens=True)
