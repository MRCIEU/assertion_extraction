"""Isolated source renewal expiry, purpose and cumulative-recovery boundaries."""
import copy
import unittest
from unittest.mock import patch
from schema_study.execution.native_authority import CEILINGS,validate_round_requested,validate_source_renewal
from schema_study.execution.resource_contract import digest,ResourceError

class SourceRenewalTests(unittest.TestCase):
 def setUp(self):
  self.project={'valid_until':'2026-12-13T23:59:00+00:00'}
  self.proof={'approved':True,'institutional_permission':True,'budget_class':'semantic_validation','project_sha256':digest(self.project),'bucket_ceilings':CEILINGS,'maximum_total_gpu_seconds':1200,'maximum_concurrency':6,'valid_from':'2026-12-09T11:32:00+00:00','valid_until':self.project['valid_until'],'unit_ids':['four-source-requests']}
  self.a={'budget_class':'semantic_validation','valid_until':self.project['valid_until'],'delegated_workload':'four-source-requests'}
  self.g={'bucket_ceilings':CEILINGS,'expiry_renewal':'formal','source_validation_renewal':'source'}
  self.data={'entries':{},'phases':{},'entry_phases':{}};self.now='2026-12-09T12:00:00+00:00'
 def bound(self,r):return self.proof if r=='source' else self.g
 def check(self,seconds):
  with patch('schema_study.execution.native_authority.effective_project',return_value=self.project),patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):validate_round_requested(self.data,self.a,{'walltime_seconds':seconds,'gpus':1},self.g,now=self.now)
 def test_exact_initial_ceiling(self):
  self.check(1200)
  with self.assertRaises(ResourceError):self.check(1201)
 def test_failed_attempt_and_reservation_both_count(self):
  self.data={'entries':{'old':{'state':'settled','actual_gpu_seconds':230},'live':{'state':'pending','reserved_gpu_seconds':400}},'phases':{'p':{'approval':{'delegated_work_package':'grant'}}},'entry_phases':{'old':'p','live':'p'}}
  self.check(570)
  with self.assertRaises(ResourceError):self.check(571)
 def test_expired_or_missing_permission_rejected(self):
  self.now='2026-12-14T00:00:00+00:00'
  with self.assertRaises(ResourceError):self.check(1200)
  self.now='2026-12-09T12:00:00+00:00';self.proof['institutional_permission']=False
  with self.assertRaises(ResourceError):self.check(1200)
 def test_scope_and_capacity_not_expandable(self):
  for key,value in [('unit_ids',['other']),('maximum_total_gpu_seconds',1201),('budget_class','formal_native')]:
   old=self.proof[key];self.proof[key]=value
   with self.assertRaises(ResourceError):self.check(1200)
   self.proof[key]=old

 def test_source_does_not_spend_formal_requested_round(self):
  data={'entries':{'source':{'state':'pending','proposal':{'walltime_seconds':1200,'gpus':1}}},'phases':{'p':{'approval':{'budget_class':'semantic_validation','delegated_work_package':'grant'}}},'entry_phases':{'source':'p'}}
  with patch('schema_study.execution.work_package_authority.bound_document',return_value={'maximum_requested_gpu_seconds':273600,'expiry_renewal':'formal'}):
   validate_round_requested(data,{'budget_class':'formal_native'},{'walltime_seconds':273600},self.g)
