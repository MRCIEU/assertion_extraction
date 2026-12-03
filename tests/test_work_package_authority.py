"""Synthetic-only bounded delegation; no GPU, scheduler, or research records."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from schema_study.execution.resource_contract import ResourceError, digest
from schema_study.execution.resource_phases import frozen_retry_key, bundle, validate_phase
from schema_study.execution.work_package_authority import validate_authority, validate_derived_attempt, delegated_profile_permitted
from test_resource_accounting import fixture, proposal, resign, NOW, CREATED


class DelegationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic-delegation-')
        self.root = Path(self.temp.name)
        self.a, self.profile, self.work, *_ = fixture(self.root)
        self.unit = self.work['units'][0]
        resource = {'account':self.profile['account'], 'partition':self.profile['partition'], 'qos':'normal',
                    'gres':'gpu:synthetic:1', 'gpus':1, 'cpus':4, 'memory_mib':32768, 'walltime_seconds':600,
                    'min_gpu_memory_mib':23000, 'gpu_name_pattern':'synthetic GPU'}
        self.profile['compatible_resources_by_mode'] = {'inference_smoke':{'rtx3090':resource}}
        self.a['scheduler']['profile_sha256'] = digest(self.profile)
        old = proposal(self.a, self.work); old.update(attempt_id='old',retry_of=[]); resign(old)
        key = old['execution_id']; self.old = key
        phasekey = digest(self.a)
        self.data = {'project_approval':{'version':'resource-project-approval-v1','state':'approved',
            'approval_id':'synthetic-project','authority':'synthetic','statement':'synthetic only',
            'project_id':self.a['project_id'],'ledger_path':self.a['ledger_path'],'total_gpu_seconds':7200,
            'max_concurrency':2,'valid_from':CREATED,'valid_until':self.a['valid_until'],
            'permitted_profile_sha256':[digest(self.profile)]},
            'entries':{key:{'proposal':old,'state':'settled','actual_gpu_seconds':117,'accounting':{'state':'FAILED'}}},
            'phases':{phasekey:bundle(self.a,self.profile,self.work)},'entry_phases':{key:phasekey},'receipts':{}}
        source = self.root/'researcher.txt'; source.write_text('Synthetic approval source; never authorises real execution.')
        self.grant = {'version':'bounded-work-package-authority-v1','state':'approved','authority':'synthetic-test-only',
            'work_package_id':'synthetic-package','source':self.ref(source),'project_id':self.a['project_id'],
            'ledger_path':self.a['ledger_path'],'project_ceiling':7200,'max_concurrency':2,
            'valid_from':CREATED,'valid_until':self.a['valid_until'],'maximum_new_attempts_per_workload':2,
            'baseline_execution_ids':[key],'historical_gpu_seconds':117,
            'scientific_frozen_keys':{'inference':frozen_retry_key(self.unit)},
            'scientific_configuration_changes':False,'model_checkpoint_changes':False,
            'quantisation':False,'truncation':False,'offload':False,'multi_gpu':False,
            'institutional_permission':{'confirmed':True,'evidence':'synthetic'},
            'institutional_scope':{'account':resource['account'],'partition':resource['partition'],'qos':'normal',
                'inference_gres':[resource['gres']],'minimum_memory_mib':{'inference':23000}},
            'allowed_actions':['walltime_adjustment_within_project_envelope']}
        self.a = copy.deepcopy(self.a)
        self.a.update(approval_id='derived',budget_id='derived',delegated_workload='inference',
            project_approval_sha256=digest(self.data['project_approval']),phase_authorisation='explicit_new_execution_phase')
        self.a['delegated_work_package'] = self.write('authority.json',self.grant)
        observed = self.write('device.json',{'device_count':1,'devices':[{'name':'synthetic GPU',
            'memory_mib':24124,'bf16_supported':True}]})
        self.capacity = {'rtx3090':{'eligible':True,'historically_observed_memory_mib':24124,
                                  'runtime_memory_gate_retained':True,'existing_diagnostic':observed}}
        self.q = proposal(self.a,self.work)
        self.q.update(attempt_id='new-1',retry_of=[key],gpu_profile='rtx3090',
            capacity_selection={'evidence':self.write('capacity.json',self.capacity)})
        resign(self.q)
        self.a['execution_attempts']=[{k:self.q[k] for k in ('attempt_id','execution_id','retry_of')}]

    def tearDown(self): self.temp.cleanup()
    def ref(self,path): return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    def write(self,name,value):
        path=self.root/name; path.write_text(json.dumps(value)); return self.ref(path)
    def validate(self): return validate_derived_attempt(self.data,self.a,self.profile,self.work,self.q,now=NOW)
    def add_failed(self,name):
        q=copy.deepcopy(self.q);q['attempt_id']=name;resign(q);key=q['execution_id']
        phasekey=digest(self.a);self.data['phases'][phasekey]=bundle(self.a,self.profile,self.work)
        self.data['entries'][key]={'proposal':q,'state':'settled','actual_gpu_seconds':50,'accounting':{'state':'FAILED'}}
        self.data['entry_phases'][key]=phasekey
        self.q['retry_of'].append(key);resign(self.q)
        return key

    def test_initial_phase_and_first_attempt_pass(self):
        validate_phase(self.data,self.a,self.profile,self.work,now=NOW)
        self.validate()

    def test_capacity_name_uses_same_regex_as_runtime(self):
        self.profile['compatible_resources_by_mode']['inference_smoke']['rtx3090']['gpu_name_pattern']='SYNTHETIC.*gpu'
        self.validate()

    def test_second_requires_correction_and_terminal_accounting(self):
        key=self.add_failed('first')
        with self.assertRaisesRegex(ResourceError,'Corrective'):self.validate()
        self.a['delegated_recovery']={'previous_execution_id':key,'corrective_action':'Synthetic launcher fix',
            'failure_class':'technical','evidence':self.write('fix.json',{'synthetic':True})}
        self.validate()
        self.data['entries'][key]['state']='running'
        with self.assertRaisesRegex(ResourceError,'terminal'):self.validate()

    def test_third_attempt_is_rejected(self):
        self.add_failed('first');self.add_failed('second')
        with self.assertRaisesRegex(ResourceError,'attempt limit'):self.validate()

    def test_scientific_change_and_accepted_output_are_rejected(self):
        self.work['units'][0]['identity']['prompt']='changed'
        with self.assertRaisesRegex(ResourceError,'scientific'):self.validate()
        self.work['units'][0]['identity']['prompt']='synthetic-prompt'
        self.data['receipts'][self.unit['unit_id']]={'accepted':True}
        with self.assertRaisesRegex(ResourceError,'Accepted'):self.validate()

    def test_changed_source_and_expiry_are_rejected(self):
        with self.assertRaisesRegex(ResourceError,'expired'):
            validate_authority(self.data,self.a,now='2030-01-03T00:00:00+00:00')
        Path(self.grant['source']['path']).write_text('changed')
        with self.assertRaisesRegex(ResourceError,'source changed'):self.validate()

    def test_capacity_and_institutional_scope_cannot_be_guessed(self):
        resource=self.profile['compatible_resources_by_mode']['inference_smoke']['rtx3090']
        resource['partition']='other'
        with self.assertRaisesRegex(ResourceError,'institutional'):self.validate()
        resource['partition']=self.grant['institutional_scope']['partition']
        self.capacity['rtx3090']['historically_observed_memory_mib']=19968
        self.q['capacity_selection']['evidence']=self.write('insufficient.json',self.capacity)
        with self.assertRaisesRegex(ResourceError,'capacity'):self.validate()

    def test_provenance_and_baseline_cannot_be_reset(self):
        self.q['retry_of']=[]
        with self.assertRaisesRegex(ResourceError,'every previous'):self.validate()
        self.grant['historical_gpu_seconds']=0
        self.a['delegated_work_package']=self.write('reset.json',self.grant)
        with self.assertRaisesRegex(ResourceError,'Historical'):self.validate()

    def test_only_walltime_profile_adjustment_is_delegated(self):
        changed=copy.deepcopy(self.profile)
        changed['compatible_resources_by_mode']['inference_smoke']['rtx3090']['walltime_seconds']=900
        self.assertTrue(delegated_profile_permitted(self.data,self.a,changed,now=NOW))
        changed['compatible_resources_by_mode']['inference_smoke']['rtx3090']['cpus']=8
        self.assertFalse(delegated_profile_permitted(self.data,self.a,changed,now=NOW))

    def test_legacy_approval_has_no_delegation(self):
        self.a.pop('delegated_work_package')
        self.assertIsNone(validate_authority(self.data,self.a,now=NOW))


if __name__=='__main__': unittest.main()
