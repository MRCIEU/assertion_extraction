import copy, unittest
from schema_study.extraction.joint_extraction import checkpoint_training_binding, condition_identity
class EvaluationTrainingBinding(unittest.TestCase):
 def setUp(self):
  self.c={'group':'B'};self.t={'scientific':{'seed':13,'revision':'fixed'},'runtime':{'max_context_tokens':1671,'max_batched_tokens':1671,'max_new_tokens':384}}
 def test_capacity_preserves_original_checkpoint_identity(self):
  e=copy.deepcopy(self.t);e['runtime'].update(max_context_tokens=14370,max_batched_tokens=13986)
  self.assertEqual(checkpoint_training_binding(self.c,e,'data',self.t),condition_identity(self.c,self.t,'data'))
  self.assertNotEqual(condition_identity(self.c,e,'data'),condition_identity(self.c,self.t,'data'))
 def test_science_and_decoding_changes_fail(self):
  for section,key,value in [('scientific','seed',14),('scientific','revision','other'),('runtime','max_new_tokens',128)]:
   e=copy.deepcopy(self.t);e[section][key]=value
   with self.assertRaises(ValueError):checkpoint_training_binding(self.c,e,'data',self.t)
 def test_zero_shot_cannot_claim_training_binding(self):
  with self.assertRaises(ValueError):checkpoint_training_binding({'group':'A'},self.t,'data',self.t)
 def test_invalid_capacity_fails(self):
  e=copy.deepcopy(self.t);e['runtime']['max_context_tokens']=None
  with self.assertRaises(ValueError):checkpoint_training_binding(self.c,e,'data',self.t)
