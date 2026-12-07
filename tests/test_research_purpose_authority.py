import unittest
from unittest.mock import patch
from schema_study.execution.research_purpose_authority import validate_attempt
from schema_study.execution.resource_contract import COUNTERS,PER_ITEM,digest
from schema_study.execution.resource_phases import frozen_retry_key
class PurposeLimits(unittest.TestCase):
 def setUp(self):
  self.u={'unit_id':'synthetic','kind':'inference','identity':{},'items':[],'conditions':[],**{k:0 for k in COUNTERS+PER_ITEM}}
  self.g={'work_package_id':'fixed-study','permitted_profile_sha256':[digest({})],'purpose_ceilings':{'source_processing':18000},'unit_gpu_ceilings':{'synthetic':1200},'frozen_units':{'synthetic':frozen_retry_key(self.u)},'unit_purposes':{'synthetic':'source_processing'},'valid_until':'2026-12-07T12:00:00+00:00','maximum_attempts':2,'maximum_workers':2}
  self.q={'unit_ids':['synthetic'],'walltime_seconds':1200};self.d={'entries':{},'phases':{},'entry_phases':{}}
 def check(self):return validate_attempt(self.d,{'budget_class':'source_processing'},{},{'units':[self.u]},self.q,self.g,now='2026-12-05T22:00:00+00:00')
 def test_exact_bound_and_frozen_population(self):
  self.check();self.q['walltime_seconds']=1201
  with self.assertRaises(ValueError):self.check()
  self.q['walltime_seconds']=1200;self.u['items']=['different']
  with self.assertRaises(ValueError):self.check()
 def test_failed_cost_remains_inside_pilot_limit(self):
  self.d={'entries':{'old':{'state':'settled','actual_gpu_seconds':100,'proposal':{'unit_ids':['synthetic']}}},'entry_phases':{'old':'phase'},'phases':{'phase':{'approval':{'delegated_work_package':'grant','budget_class':'source_processing'}}}}
  with patch('schema_study.execution.work_package_authority.bound_document',return_value=self.g):
   with self.assertRaises(ValueError):self.check()
   self.q['walltime_seconds']=1100;self.check()

 def test_one_attempt_scope_cannot_recover(self):
  self.g['maximum_attempts']=1
  self.d={'entries':{'old':{'state':'settled','actual_gpu_seconds':0,'proposal':{'unit_ids':['synthetic']}}},'entry_phases':{'old':'phase'},'phases':{'phase':{'approval':{'delegated_work_package':'grant','budget_class':'source_processing'}}}}
  with patch('schema_study.execution.work_package_authority.bound_document',return_value=self.g):
   with self.assertRaisesRegex(ValueError,'attempt'):self.check()
