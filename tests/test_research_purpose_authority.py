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
 def test_planned_duration_cannot_be_used_for_retry(self):
  self.u.update(kind='training',training_steps=10)
  limits={'synthetic':[600,600]}
  self.g.update(maximum_attempts=1,planned_training_seconds=limits,resource_envelope='envelope',
                frozen_units={'synthetic':frozen_retry_key(self.u)})
  self.q.update(retry_of=[],walltime_seconds=600)
  docs={'envelope':dict(planned_training_seconds=limits),'grant':self.g}
  with patch('schema_study.execution.work_package_authority.bound_document',side_effect=docs.__getitem__):
   self.check()
   self.d={'entries':{'old':{'state':'settled','actual_gpu_seconds':100,'proposal':{'unit_ids':['synthetic']}}},'entry_phases':{'old':'phase'},'phases':{'phase':{'approval':{'delegated_work_package':'grant','budget_class':'source_processing'}}}}
   with self.assertRaises(ValueError):self.check()
   self.q['planned_continuation']='bound'
   self.check()
   self.q['retry_of']=['old']
   with self.assertRaises(ValueError):self.check()
   self.q.update(retry_of=[],walltime_seconds=601)
   with self.assertRaises(ValueError):self.check()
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

 def test_requested_duration_is_not_refunded_by_cheap_failure(self):
  self.g['maximum_requested_gpu_seconds_by_purpose']={'source_processing':1200}
  self.g['unit_requested_gpu_ceilings']={'synthetic':1200}
  self.d={'entries':{'old':{'state':'settled','actual_gpu_seconds':1,'proposal':{'unit_ids':['synthetic'],'walltime_seconds':1000,'gpus':1}}},'entry_phases':{'old':'phase'},'phases':{'phase':{'approval':{'delegated_work_package':'grant','budget_class':'source_processing'}}}}
  with patch('schema_study.execution.work_package_authority.bound_document',return_value=self.g):
   self.q['walltime_seconds']=200;self.check()
   self.q['walltime_seconds']=201
   with self.assertRaisesRegex(ValueError,'requested'):self.check()

class ExplicitWorkerAuthority(unittest.TestCase):
 def test_worker_limit_is_explicit_and_bounded_by_project(self):
  from schema_study.execution.research_purpose_authority import validate_authority
  env={'state':'approved','purpose_subceilings':{'validation':4200},'maximum_additional_gpu_seconds':4200,'maximum_workers':6,'maximum_attempts_per_logical_allocation':2}
  project={'project_id':'synthetic','ledger_path':'/synthetic/ledger','max_concurrency':6,'valid_until':'2026-12-13T23:59:00+00:00','work_package_resource_envelopes':['envelope']}
  grant={'version':'bounded-research-purpose-authority-v1','state':'approved','project_id':'synthetic','ledger_path':'/synthetic/ledger','resource_envelope':'envelope','confirmation':'confirmation','purpose_ceilings':{'validation':4200},'valid_from':'2026-12-07T21:04:22+00:00','valid_until':project['valid_until'],'maximum_workers':6,'maximum_attempts':2,'frozen_sample':'sample','source_specification':'spec','work_package_id':'synthetic-validation'}
  approval={'project_id':'synthetic','ledger_path':'/synthetic/ledger','valid_until':project['valid_until']}
  with patch('schema_study.execution.research_purpose_authority.effective_project',return_value=project),patch('schema_study.execution.work_package_authority.bound_document',side_effect=lambda key: {'envelope':env,'confirmation':{'approved':True},'sample':{},'spec':{}}[key]):
   validate_authority({'phases':{}},approval,grant,now='2026-12-07T21:05:00+00:00')
   for workers in (0,7,True):
    grant['maximum_workers']=workers;env['maximum_workers']=workers
    with self.assertRaisesRegex(ValueError,'Worker'):validate_authority({'phases':{}},approval,grant,now='2026-12-07T21:05:00+00:00')
   grant['maximum_workers']=6;env['maximum_workers']=2
   with self.assertRaisesRegex(ValueError,'Worker'):validate_authority({'phases':{}},approval,grant,now='2026-12-07T21:05:00+00:00')
