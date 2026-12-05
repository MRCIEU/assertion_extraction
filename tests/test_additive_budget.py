import copy,unittest
from unittest.mock import patch
from schema_study.execution.resource_project_amendment import validate_live_budget_extension
class AdditiveBudget(unittest.TestCase):
 def setUp(self):
  self.old={'total_gpu_seconds':662472,'max_concurrency':6,'valid_until':'fixed','maximum_outstanding_gpu_seconds':302400,'work_package_resource_envelopes':['native']}
  self.new={**self.old,'total_gpu_seconds':720000,'work_package_resource_envelopes':['native','preliminary']}
  self.confirm={'approved':True,'total_gpu_seconds':720000,'additional_resource_envelope':'preliminary'}
 def bound(self,k):return self.confirm if k=='confirmation' else {'state':'approved','maximum_additional_gpu_seconds':126000}
 def test_exact_additive_only(self):
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
   validate_live_budget_extension({'confirmation':'confirmation'},self.new,self.old)
   for key,value in [('max_concurrency',7),('valid_until','extended'),('maximum_outstanding_gpu_seconds',400000),('work_package_resource_envelopes',['preliminary']),('total_gpu_seconds',720001)]:
    with self.assertRaises(ValueError):validate_live_budget_extension({'confirmation':'confirmation'},{**self.new,key:value},self.old)
 def test_requires_confirmation(self):
  self.confirm['approved']=False
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
   with self.assertRaises(ValueError):validate_live_budget_extension({'confirmation':'confirmation'},self.new,self.old)

class AttemptExtension(unittest.TestCase):
 def test_exact_increment_only(self):
  from schema_study.execution.native_authority import validate_attempt_limit_extension
  parent={'unit_attempt_limits':{'fixed':1}};current={'unit_attempt_limits':{'fixed':2},'parent_authority':'parent','attempt_limit_confirmation':'proof'}
  proof={'approved':True,'parent_authority':'parent','unit_attempt_limits':{'fixed':2}}
  with patch('schema_study.execution.work_package_authority.bound_document',return_value=proof):
   validate_attempt_limit_extension(parent,current)
   for bad in [{'fixed':3},{}, {'fixed':0}]:
    with self.assertRaises(ValueError):validate_attempt_limit_extension(parent,{**current,'unit_attempt_limits':bad})
  with patch('schema_study.execution.work_package_authority.bound_document',return_value={**proof,'approved':False}):
   with self.assertRaises(ValueError):validate_attempt_limit_extension(parent,current)
