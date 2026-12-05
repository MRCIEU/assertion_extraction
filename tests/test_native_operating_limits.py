"""Model-free approval-chain regression for long scientific allocations."""
import copy
import unittest
from unittest.mock import patch
from schema_study.execution.native_authority import require_recorded_limit_amendment, validate_attempt
from schema_study.execution.resource_contract import digest,COUNTERS,PER_ITEM
from schema_study.execution.resource_phases import frozen_retry_key

class OperatingLimitTests(unittest.TestCase):
    def setUp(self):
        self.confirmation={'approved':True,'maximum_single_allocation_seconds':93600,'maximum_outstanding_gpu_seconds':302400}
        self.amendment={'state':'approved','confirmation':{'path':'synthetic-confirmation'}}
        self.project={'total_gpu_seconds':662472,'max_concurrency':6,'valid_until':'2026-12-07T12:00:00+00:00',**self.confirmation}
        self.grant={'valid_until':self.project['valid_until'],'resource_limits_amendment':{'path':'synthetic-amendment'},**self.confirmation}
        self.data={'project_amendments':[{'amendment':self.amendment,'project':self.project}]}
    def bound(self,ref):
        return {'synthetic-amendment':self.amendment,'synthetic-confirmation':self.confirmation}[ref['path']]
    def test_exact_recorded_amendment_required(self):
        with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
            self.assertEqual(require_recorded_limit_amendment(self.data,self.grant),self.amendment)
            with self.assertRaises(ValueError):require_recorded_limit_amendment({'project_amendments':[]},self.grant)
            altered=copy.deepcopy(self.grant);altered['maximum_single_allocation_seconds']+=1
            with self.assertRaises(ValueError):require_recorded_limit_amendment(self.data,altered)
    def test_no_implicit_total_concurrency_or_expiry_increase(self):
        with patch('schema_study.execution.work_package_authority.bound_document',side_effect=self.bound):
            for key,value in [('total_gpu_seconds',662473),('max_concurrency',7),('valid_until','2026-12-08T12:00:00+00:00')]:
                changed=copy.deepcopy(self.data);changed['project_amendments'][0]['project'][key]=value
                with self.assertRaises(ValueError):require_recorded_limit_amendment(changed,self.grant)
    def test_long_attempt_still_checks_exact_duration_and_expiry(self):
        unit={'unit_id':'synthetic-training','identity':{},'kind':'training','items':[],
              'conditions':[{'entity':'E2','predicate':'P3'}],**{k:0 for k in COUNTERS+PER_ITEM}}
        grant={**self.grant,'permitted_profile_sha256':[digest({})],'frozen_units':{unit['unit_id']:frozen_retry_key(unit)},
               'unit_buckets':{unit['unit_id']:'formal_native'},'unit_attempt_limits':{unit['unit_id']:1}}
        args=({'entries':{}},{'budget_class':'formal_native'},{},{'units':[unit]})
        proposal={'unit_ids':[unit['unit_id']],'walltime_seconds':93600}
        validate_attempt(*args,proposal,grant,now='2026-12-05T06:00:00+00:00')
        with self.assertRaises(ValueError):validate_attempt(*args,{**proposal,'walltime_seconds':93601},grant,now='2026-12-05T06:00:00+00:00')
        with self.assertRaises(ValueError):validate_attempt(*args,proposal,grant,now='2026-12-06T12:00:00+00:00')

    def test_live_limit_extension_preserves_queued_profiles_and_resource_authority(self):
        from schema_study.execution.resource_project_amendment import validate_live_operating_limits
        old={'maximum_single_allocation_seconds':28800,'maximum_outstanding_gpu_seconds':172800,
             'total_gpu_seconds':662472,'max_concurrency':6,'valid_until':self.project['valid_until'],
             'permitted_profile_sha256':['existing'],'work_package_resource_envelopes':['original']}
        new={**old,**{k:self.confirmation[k] for k in ('maximum_single_allocation_seconds','maximum_outstanding_gpu_seconds')},
             'permitted_profile_sha256':['existing','new']}
        with patch('schema_study.execution.work_package_authority.bound_document',return_value=self.confirmation):
            validate_live_operating_limits(self.amendment,new,old)
            for key,value in [('max_concurrency',7),('total_gpu_seconds',700000),('permitted_profile_sha256',['new']),
                              ('valid_until','2026-12-08T12:00:00+00:00'),('work_package_resource_envelopes',['replaced'])]:
                with self.assertRaises(ValueError):validate_live_operating_limits(self.amendment,{**new,key:value},old)

    def test_live_limit_reduction_or_unconfirmed_extension_is_rejected(self):
        from schema_study.execution.resource_project_amendment import validate_live_operating_limits
        old={'maximum_single_allocation_seconds':28800,'maximum_outstanding_gpu_seconds':172800,'total_gpu_seconds':662472}
        with patch('schema_study.execution.work_package_authority.bound_document',return_value=self.confirmation):
            with self.assertRaises(ValueError):validate_live_operating_limits(self.amendment,{**old,'maximum_single_allocation_seconds':93601,'maximum_outstanding_gpu_seconds':302400},old)
            with self.assertRaises(ValueError):validate_live_operating_limits(self.amendment,{**old,'maximum_single_allocation_seconds':14400,'maximum_outstanding_gpu_seconds':302400},old)

if __name__=='__main__':unittest.main()
