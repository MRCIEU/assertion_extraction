import copy
import unittest
from schema_study.execution.resource_contract import digest
from schema_study.execution.resource_project_amendment import project_at_authority

class AnchorTests(unittest.TestCase):
    def fixture(self, **changes):
        old = {'project_id':'synthetic', 'ledger_path':'/synthetic', 'total_gpu_seconds':720000,
               'max_concurrency':6, 'valid_until':'2026-12-13T23:59:00+00:00',
               'work_package_resource_envelopes':['old']}
        new = {**old, 'total_gpu_seconds':750000, 'work_package_resource_envelopes':['old','new'], **changes}
        amendment = {'state':'approved','authority':'synthetic','statement':'synthetic',
                     'previous_project_sha256':digest(old),'new_project_sha256':digest(new),'additive_budget_only':True}
        return old, {'project_approval':old, 'project_amendments':[{'amendment':amendment,'project':new}]}
    def test_additive_budget_retains_original_anchor(self):
        old, data = self.fixture()
        self.assertEqual(project_at_authority(data,digest(old)),old)
        self.assertEqual(project_at_authority(data,digest(data['project_amendments'][0]['project']))['total_gpu_seconds'],750000)
    def test_other_policy_changes_and_unknown_anchor_rejected(self):
        for changes in ({'max_concurrency':7},{'valid_until':'2026-12-14T23:59:00+00:00'},
                        {'total_gpu_seconds':700000},{'work_package_resource_envelopes':['new']}):
            old,data=self.fixture(**changes)
            with self.assertRaises(ValueError):project_at_authority(data,digest(old))
        old,data=self.fixture()
        with self.assertRaises(ValueError):project_at_authority(data,'f'*64)
        data['project_amendments'][0]['amendment']['additive_budget_only']=False
        with self.assertRaises(ValueError):project_at_authority(data,digest(old))
