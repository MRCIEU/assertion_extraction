"""Synthetic purpose renewal: history, expiry and requested durations remain binding."""
import copy,unittest
from unittest.mock import patch
from schema_study.execution.native_authority import validate_explicit_renewal,validate_round_requested,CEILINGS
from schema_study.execution.resource_contract import digest
class RenewalTests(unittest.TestCase):
 def setUp(self):
  self.parent={'valid_until':'2026-12-07T12:00:00+00:00','bucket_ceilings':CEILINGS}
  self.project={'total_gpu_seconds':720000,'max_concurrency':6,'valid_until':'2026-12-13T23:59:00+00:00'}
  self.g={'expiry_renewal':'renewal','parent_authority':'parent','valid_until':self.project['valid_until'],'bucket_ceilings':CEILINGS,'maximum_single_allocation_seconds':28800,'maximum_outstanding_gpu_seconds':172800}
  self.r={'approved':True,'institutional_permission':True,'parent_authority':'parent','project_sha256':digest(self.project),'previous_valid_until':self.parent['valid_until'],'valid_until':self.g['valid_until'],'project_ceiling':720000,'max_concurrency':6,'budget_class':'formal_native','bucket_ceilings':CEILINGS,'maximum_requested_gpu_seconds':273600,'maximum_single_allocation_seconds':28800,'maximum_first_wave_allocations':5,'round_id':'synthetic'}
 def bound(self,r):return {'renewal':self.r,'parent':self.parent,'grant':self.g}[r]
 def test_exact_permission_and_purpose(self):
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
   validate_explicit_renewal(self.g,self.project)
   for k,v in [('institutional_permission',False),('approved',False),('budget_class','semantic_validation'),('maximum_requested_gpu_seconds',300000),('project_sha256','wrong'),('valid_until','2026-12-14T00:00:00+00:00')]:
    old=self.r[k];self.r[k]=v
    with self.assertRaises(ValueError):validate_explicit_renewal(self.g,self.project)
    self.r[k]=old
 def test_later_planned_segments_inherit_one_round(self):
  child={**self.g,'parent_authority':'grant'}
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
   self.assertEqual(validate_explicit_renewal(child,self.project),self.r)
 def test_consumption_does_not_refund_requested_time(self):
  d={'entries':{'x':{'state':'settled','actual_gpu_seconds':1,'proposal':{'walltime_seconds':270000,'gpus':1}}},'entry_phases':{'x':'p'},'phases':{'p':{'approval':{'delegated_work_package':'grant'}}}}
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
   validate_round_requested(d,{'budget_class':'formal_native'},{'walltime_seconds':3600},self.g)
   with self.assertRaises(ValueError):validate_round_requested(d,{'budget_class':'formal_native'},{'walltime_seconds':3601},self.g)
   with self.assertRaises(ValueError):validate_round_requested(d,{'budget_class':'semantic_validation'},{'walltime_seconds':1},self.g)
 def test_released_unsubmitted_does_not_spend_but_submitted_does(self):
  d={'entries':{'x':{'state':'released','proposal':{'walltime_seconds':273600}}},'entry_phases':{'x':'p'},'phases':{'p':{'approval':{'delegated_work_package':'grant'}}}}
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
   validate_round_requested(d,{'budget_class':'formal_native'},{'walltime_seconds':1},self.g)
   d['entries']['x']['job_id']='123'
   with self.assertRaises(ValueError):validate_round_requested(d,{'budget_class':'formal_native'},{'walltime_seconds':1},self.g)
 def test_renewal_evidence_is_a_runtime_byte_dependency(self):
  import tempfile,pathlib,json,hashlib
  from schema_study.execution.validated_history import authority_dependencies
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'renewal.json';p.write_text(json.dumps({'approved':True}))
   g=pathlib.Path(d)/'grant.json';g.write_text(json.dumps({'expiry_renewal':{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}}))
   ref={'path':str(g),'sha256':hashlib.sha256(g.read_bytes()).hexdigest()}
   refs,_=authority_dependencies({'delegated_work_package':ref});self.assertEqual(len(refs),2)
   p.write_text(json.dumps({'approved':False}))
   with self.assertRaises(ValueError):authority_dependencies({'delegated_work_package':ref})
if __name__=='__main__':unittest.main()
