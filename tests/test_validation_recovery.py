"""Synthetic regression for CLI capability identity and bounded recovery contracts."""
import copy, runpy, unittest
from unittest.mock import patch
from schema_study.execution.resource_contract import ResourceError,digest
from schema_study.execution.validation_recovery import reduced_profile_permitted,recovery_workload
from schema_study.execution.readiness_capability import ReadinessGate,TOKEN

class CapabilityTests(unittest.TestCase):
    def test_module_execution_uses_the_same_capability_class(self):
        # Exercise the exact double module identity that broke `python -m` launches.
        cli=runpy.run_module('schema_study.execution.model_validation',run_name='synthetic_cli')
        self.assertIs(cli['ReadinessGate'],ReadinessGate)
        self.assertIs(cli['TOKEN'],TOKEN)
        from schema_study.execution.encoder_validation import EncoderGate
        self.assertTrue(issubclass(EncoderGate,ReadinessGate))
        with self.assertRaises(ResourceError):ReadinessGate(object(),{},{},None,'1')
    def test_fake_and_inactive_capabilities_fail_before_loading(self):
        from schema_study.extraction.joint_extraction import load_runtime
        for gate in (object(),ReadinessGate(TOKEN,{},{},None,'1')):
            if isinstance(gate,ReadinessGate):gate.active=False
            with self.assertRaises(PermissionError):load_runtime({}, {"scientific":{"group":"A"}}, {},gate,training=False,readiness=True)

class ReducedResourceTests(unittest.TestCase):
    def test_only_walltime_can_decrease(self):
        p={'compatible_resources_by_mode':{'lora':{'rtx3090':{'walltime_seconds':3600,'gres':'gpu:rtx_3090:1','gpus':1}}},'account':'synthetic'}
        a={'delegated_work_package':{'sha256':'synthetic'}};g={'permitted_profile_sha256':[digest(p)]};d={'phases':{'old':{'approval':a,'profile':p}}}
        new=copy.deepcopy(p);new['compatible_resources_by_mode']['lora']['rtx3090']['walltime_seconds']=1200
        self.assertTrue(reduced_profile_permitted(d,a,new,g))
        bad=copy.deepcopy(new);bad['account']='other';self.assertFalse(reduced_profile_permitted(d,a,bad,g))
        for value in (0,3601):
            bad=copy.deepcopy(new);bad['compatible_resources_by_mode']['lora']['rtx3090']['walltime_seconds']=value
            with self.assertRaises(ResourceError):reduced_profile_permitted(d,a,bad,g)

class DeterminismTests(unittest.TestCase):
    def test_fail_closed_determinism(self):
        try:import torch
        except ImportError:self.skipTest('Torch CPU test runs on BP1')
        from schema_study.execution.encoder_validation import deterministic_execution
        report=deterministic_execution()
        self.assertTrue(report['deterministic_algorithms']);self.assertFalse(report['warn_only'])
        self.assertEqual(report['cublas_workspace_config'],':4096:8')
        torch.use_deterministic_algorithms(False)

class RecoveryConcurrencyTests(unittest.TestCase):
    def test_second_attempt_inherits_only_original_slot(self):
        from schema_study.execution.resource_project_amendment import scoped_validation_executions
        old={'production_purpose':'bounded_readiness','delegated_work_package':{'path':'synthetic','sha256':'x'},'delegated_workload':'A','execution_attempts':[{'execution_id':'root','retry_of':[]}]}
        new=copy.deepcopy(old);new['execution_attempts']=[{'execution_id':'retry','retry_of':['root']}]
        new['delegated_recovery']={'previous_execution_id':'root','corrective_action':'class identity repair','evidence':{'path':'synthetic','sha256':'x'}}
        data={'phases':{'old':{'approval':old},'new':{'approval':new}},'entries':{'root':{'state':'settled'}}}
        grant={'execution_ids':['root','second','third']}
        with patch('schema_study.execution.work_package_authority.bound_document',return_value={}):
            self.assertEqual(scoped_validation_executions(data,grant)['retry'],'root')
            new['delegated_workload']='other'
            self.assertNotIn('retry',scoped_validation_executions(data,grant))
            new['delegated_workload']='A';data['entries']['root']['state']='running'
            self.assertNotIn('retry',scoped_validation_executions(data,grant))

if __name__=='__main__':unittest.main()
