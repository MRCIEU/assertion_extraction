"""Synthetic fixtures: a new method must preserve every historical source cost."""
import copy,unittest
from unittest.mock import patch
from schema_study.execution.research_purpose_authority import validate_existing_purpose_suballocation

class ExistingPurposeTests(unittest.TestCase):
 def setUp(self):
  self.grant={'existing_purpose_suballocation':'proof','confirmation':'confirmation','work_package_id':'new','resource_envelope':'envelope','purpose_ceilings':{'semantic_validation':780},'maximum_workers':1,'maximum_attempts':1}
  self.parent={'work_package_id':'parent','resource_envelope':'envelope','bucket_ceilings':{'semantic_validation':2400},'source_validation_renewal':'renewal'}
  self.proof={'approved':True,'institutional_permission':True,'confirmation':'confirmation','work_package_id':'new','resource_envelope':'envelope','budget_class':'semantic_validation','maximum_new_gpu_seconds':780,'historical_phase_sha256':['one','two'],'parent_authority':'parent','parent_bucket_ceiling':2400,'parent_work_package_id':'parent','shared_purpose_ceiling':1200,'historical_actual_gpu_seconds':417}
  self.docs={'proof':self.proof,'parent':self.parent,'old':self.parent,'new':self.grant,'renewal':{'maximum_total_gpu_seconds':1200,'budget_class':'semantic_validation'}}
  self.data={'phases':{p:{'approval':{'budget_class':'semantic_validation','delegated_work_package':'old' if p!='new' else 'new'}} for p in ('one','two','new')},'entry_phases':{'a':'one','b':'two'},'entries':{'a':{'state':'settled','actual_gpu_seconds':111},'b':{'state':'settled','actual_gpu_seconds':306}}}
 def check(self,n=780):
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=lambda r:self.docs[r]):validate_existing_purpose_suballocation(self.data,self.grant,proposed_seconds=n)
 def test_exact_remaining(self):
  self.check(783)
  with self.assertRaises(ValueError):self.check(784)
 def test_historical_second_phase_cannot_disappear(self):
  del self.data['entries']['b']
  with self.assertRaises(ValueError):self.check()
 def test_live_old_reservation_counts(self):
  self.data['entry_phases']['c']='one';self.data['entries']['c']={'state':'pending','reserved_gpu_seconds':4}
  with self.assertRaises(ValueError):self.check()
 def test_new_phase_cost_counts(self):
  self.data['entry_phases']['c']='new';self.data['entries']['c']={'state':'settled','actual_gpu_seconds':10}
  with self.assertRaises(ValueError):self.check()
 def test_wrong_historical_family_rejected(self):
  self.docs['foreign']={**self.parent,'source_validation_renewal':'other'};self.data['phases']['two']['approval']['delegated_work_package']='foreign'
  with self.assertRaises(ValueError):self.check()
 def test_no_retry_or_extra_worker(self):
  for k in ('maximum_attempts','maximum_workers'):
   self.grant[k]=2
   with self.assertRaises(ValueError):self.check()
   self.grant[k]=1
 def test_permission_required(self):
  self.proof['institutional_permission']=False
  with self.assertRaises(ValueError):self.check()
 def test_parent_bucket_still_applies(self):
  self.docs['earlier']={**self.parent,'source_validation_renewal':'earlier-renewal'}
  self.data['phases']['early']={'approval':{'budget_class':'semantic_validation','delegated_work_package':'earlier'}}
  self.data['entry_phases']['c']='early';self.data['entries']['c']={'state':'settled','actual_gpu_seconds':1204}
  with self.assertRaises(ValueError):self.check()
 def test_sibling_cost(self):
  self.docs['sibling']={**self.grant,'work_package_id':'other','existing_purpose_suballocation':'other-proof'}
  self.docs['other-proof']={**self.proof,'work_package_id':'other'}
  self.data['phases']['sibling']={'approval':{'budget_class':'semantic_validation','delegated_work_package':'sibling'}}
  self.data['entry_phases']['c']='sibling'
  for state,key in [('pending','reserved_gpu_seconds'),('settled','actual_gpu_seconds')]:
   self.data['entries']['c']={'state':state,key:320}
   self.check(463)
   with self.assertRaisesRegex(ValueError,'Shared source'):self.check(464)

if __name__=='__main__':unittest.main()
