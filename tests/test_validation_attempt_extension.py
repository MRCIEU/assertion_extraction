"""Synthetic-only exact scope, authority, expiry and attempt-limit regression."""
import copy,unittest
from unittest.mock import patch
from schema_study.execution.validation_attempt_extension import validate_extension
from schema_study.execution.resource_contract import digest,ResourceError

class AttemptExtensionTests(unittest.TestCase):
    def setUp(self):
        self.now='2026-12-04T04:00:00+00:00';self.expiry='2026-12-06T09:28:00+00:00'
        self.grant={'ledger_path':'synthetic','project_id':'test','project_ceiling':21600,'maximum_additional_gpu_seconds':10800,'valid_until':self.expiry}
        self.approval={'attempt_limit_extension':'extension','delegated_work_package':'original','delegated_workload':'A'}
        self.work={'units':[{'unit_id':'one','kind':'inference','identity':{'repository_commit':'old','model':'frozen'},'items':[{'input_sha256':'frozen'}],'conditions':[],**{k:0 for k in ['requests','input_tokens','output_tokens','training_steps','training_examples','target_tokens','max_input_tokens_per_request','max_output_tokens_per_request','max_sequence_tokens']}}]}
        self.q={'identity':{'repository_commit':'old','model':'frozen'},'matrix_sha256':digest(self.work),'retry_of':['first','second'],'walltime_seconds':1200,'output_destination':'unchanged'};self.q['execution_id']=digest(self.q)
        self.confirmation={'approved':True,'statement':'explicit synthetic approval','role_attempt_limits':{'A':3,'B':3},'role_maximum_gpu_seconds':{'A':1200,'B':3600},'unchanged':['cumulative_budget','scientific_inputs','acceptance_criteria','expiry']}
        self.extension={'version':'validation-attempt-extension-v1','state':'approved','authority':'synthetic','parent_authority':'original','ledger_path':'synthetic','project_id':'test','project_ceiling':21600,'package_ceiling':10800,'valid_from':self.now,'valid_until':self.expiry,'role_attempt_limits':{'A':3,'B':3},'role_maximum_gpu_seconds':{'A':1200,'B':3600},'maximum_new_gpu_seconds':4800,'confirmation':'confirmation','approved_request':'request'}
        self.request={'maximum_new_gpu_seconds':4800,'expiry_unchanged':self.expiry,'project_ceiling_unchanged':21600,'validation_ceiling_unchanged':10800,'scientific_configuration_and_inputs_unchanged':True,'requests':{'A':{'original_grant':'original','max_gpu_seconds':1200,'proposal':'proposal','workload':'work'}}}
        self.docs={'extension':self.extension,'confirmation':self.confirmation,'request':self.request,'proposal':copy.deepcopy(self.q),'work':copy.deepcopy(self.work)}
    def check(self,prior=None):
        with patch('schema_study.execution.validation_attempt_extension.bound_document',side_effect=self.docs.__getitem__):return validate_extension(self.approval,self.grant,self.q,self.work,['first','second'] if prior is None else prior,now=self.now)
    def test_exact_third_attempt_and_code_rebinding(self):
        self.assertEqual(self.check(),3)
        self.q['identity']['repository_commit']='new';self.work['units'][0]['identity']['repository_commit']='new';self.q['matrix_sha256']=digest(self.work);self.q.pop('execution_id');self.q['execution_id']=digest(self.q)
        self.assertEqual(self.check(),3)
    def test_fourth_attempt_or_missing_predecessor_rejected(self):
        for prior in (['first'],['first','second','third']):
            with self.assertRaises(ResourceError):self.check(prior)
    def test_confirmation_required(self):
        self.confirmation['approved']=False
        with self.assertRaises(ResourceError):self.check()
    def test_no_budget_expiry_or_role_expansion(self):
        for key,value in [('project_ceiling',21601),('valid_until','2026-12-07T09:28:00+00:00'),('role_attempt_limits',{'A':4,'B':3})]:
            original=self.extension[key];self.extension[key]=value
            with self.assertRaises(ResourceError):self.check()
            self.extension[key]=original
    def test_no_scientific_or_resource_change(self):
        self.q['walltime_seconds']=1201
        with self.assertRaises(ResourceError):self.check()
        self.q['walltime_seconds']=1200;self.work['units'][0]['items'][0]['input_sha256']='changed'
        with self.assertRaises(ResourceError):self.check()
    def test_another_workload_or_parent_grant_rejected(self):
        self.approval['delegated_workload']='C'
        with self.assertRaises(ResourceError):self.check()
        self.approval['delegated_workload']='A';self.approval['delegated_work_package']='replacement'
        with self.assertRaises(ResourceError):self.check()

if __name__=='__main__':unittest.main()
