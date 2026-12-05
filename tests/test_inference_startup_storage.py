"""Exercise real prediction-store admission through the model-free evaluator boundary."""
import tempfile,unittest,types,json
from pathlib import Path
from unittest.mock import patch
from schema_study.extraction.joint_extraction import _evaluate_unlocked
from schema_study.preservation.prediction_storage import IncrementalPredictionStore
class StartupStore(unittest.TestCase):
 def test_model_receipt_does_not_poison_fresh_store(self):
  config={'scientific':{'group':'A'},'runtime':{'prediction_storage':'incremental-lossless-v1'}}
  condition={'condition_id':'synthetic','group':'A'}
  budget=types.SimpleNamespace(can_start=lambda *a:False,observation=lambda:{'stop_requested':True})
  gate=types.SimpleNamespace(allocation_time=budget)
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)/'condition'
   with patch('schema_study.extraction.joint_extraction.validate_configuration'),patch('schema_study.extraction.joint_extraction.load_runtime',return_value=(object(),object())),patch.dict('sys.modules',{'torch':types.ModuleType('torch')}):
    result=_evaluate_unlocked(condition,config,{},[{'condition_id':'synthetic','split':'test','example_id':'first'}],out,gate,data_identity='synthetic')
   self.assertEqual(result['status'],'paused_at_request_boundary')
   self.assertTrue((out/'model_loaded.json').is_file())
   marker=json.loads((out/'INCREMENTAL_PREDICTIONS.json').read_text())
   IncrementalPredictionStore(out,marker['binding'])
 def test_unrelated_existing_outputs_still_fail(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'unrelated.json').write_text('{}')
   with self.assertRaises(ValueError):IncrementalPredictionStore(p,'synthetic')
