"""Synthetic-only readiness authority and guard regression."""
import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from schema_study.execution.resource_contract import ResourceError,digest
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.model_validation_contract import validate_authority,validate_attempt
from schema_study.extraction.joint_extraction import configurations,validate_configuration,load_runtime

class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        def doc(name,x):
            p=self.root/name;p.write_text(json.dumps(x));return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        self.doc=doc;source=doc('source.json',{'synthetic':True});permission=doc('permission.json',{'eligible':True,'account':'approved-project','partition':'gpu','qos':'normal','allowed_gres':['gpu:rtx_3090:1'],'max_project_concurrency':2})
        env=doc('envelope.json',{'state':'approved','maximum_additional_gpu_seconds':10800})
        self.grant={'state':'approved','version':'wpf0-delegated-authority-v1','work_package_id':'WP-F0','source':source,'resource_permission':permission,
          'ledger_path':str(self.root/'ledger.json'),'project_id':'synthetic','project_ceiling':21600,'max_concurrency':2,'maximum_additional_gpu_seconds':10800,
          'acquisition_byte_ceiling':550000000,'maximum_attempts_per_logical_workload':2,'formal_experiments_authorised':False,
          'valid_from':'2026-12-03T00:00:00+00:00','valid_until':'2026-12-06T09:28:00+00:00','resource_envelope':env}
        self.now='2026-12-03T18:00:00+00:00'
        self.data={'project_approval':{'total_gpu_seconds':21600,'max_concurrency':2,'valid_until':self.grant['valid_until'],'work_package_resource_envelopes':[env]},'phases':{},'entries':{},'entry_phases':{}}
        self.approval={'ledger_path':self.grant['ledger_path'],'project_id':'synthetic','valid_until':self.grant['valid_until'],'delegated_workload':'A','delegated_work_package':doc('grant-ref.json',{})}
        identity={'repository_commit':'a'*40,'model':'synthetic','environment':'synthetic'}
        self.unit={'unit_id':'fixture','kind':'inference','identity':identity,'items':[],'conditions':[{'dataset':'biored','split':'dev'}],
          'requests':1,'input_tokens':5,'output_tokens':3,'training_steps':0,'training_examples':0,'target_tokens':0,'max_input_tokens_per_request':5,'max_output_tokens_per_request':3,'max_sequence_tokens':8}
        resource={'account':'approved-project','partition':'gpu','qos':'normal','gpus':1,'gres':'gpu:rtx_3090:1','cpus':4,'memory_mib':32768,'min_gpu_memory_mib':23000,'walltime_seconds':1200}
        self.profile={'compatible_resources_by_mode':{'inference':{'rtx3090':resource}}}
        self.grant.update(permitted_profile_sha256=[digest(self.profile)],workloads={'A':{'mode':'inference','frozen_units':{'fixture':frozen_retry_key(self.unit)},'scientific_identity':{k:v for k,v in identity.items() if k!='repository_commit'}}})
        self.proposal={'unit_ids':['fixture'],'identity':identity,'logical_workloads':['A'],'gpu_profile':'rtx3090','walltime_seconds':1200}
    def tearDown(self):self.temp.cleanup()
    def check(self):validate_attempt(self.data,self.approval,self.profile,{'units':[self.unit]},self.proposal,self.grant,now=self.now)
    def test_authority_and_initial_attempt(self):
        validate_authority(self.data,self.approval,self.grant,now=self.now);self.check()
    def test_no_budget_or_formal_scope_expansion(self):
        for key,value in [('maximum_additional_gpu_seconds',10801),('formal_experiments_authorised',True),('acquisition_byte_ceiling',550000001)]:
            g=copy.deepcopy(self.grant);g[key]=value
            with self.assertRaises(ResourceError):validate_authority(self.data,self.approval,g,now=self.now)
    def test_outstanding_and_actual_share_one_envelope(self):
        self.data['phases']['p']={'approval':self.approval}
        self.data['entries']['old']={'state':'running','reserved_gpu_seconds':10000,'proposal':{'logical_workloads':['B']}}
        self.data['entry_phases']['old']='p'
        with self.assertRaises(ResourceError):self.check()
    def test_changed_inputs_and_test_split_rejected(self):
        self.unit['input_tokens']=6
        with self.assertRaises(ResourceError):self.check()
        self.unit['input_tokens']=5;self.unit['conditions'][0]['split']='test'
        self.grant['workloads']['A']['frozen_units']['fixture']=frozen_retry_key(self.unit)
        with self.assertRaises(ResourceError):self.check()
    def test_code_rebinding_allowed_science_change_not_allowed(self):
        self.proposal['identity']=dict(self.proposal['identity'],repository_commit='b'*40);self.check()
        self.proposal['identity']['model']='changed'
        with self.assertRaises(ResourceError):self.check()
    def test_recovery_requires_evidence_and_terminal_accounting(self):
        self.data['phases']['p']={'approval':self.approval};self.data['entry_phases']['old']='p'
        self.data['entries']['old']={'state':'settled','actual_gpu_seconds':20,'accounting':{'state':'FAILED'},'proposal':{'logical_workloads':['A']}}
        with self.assertRaises(ResourceError):self.check()
        self.approval['delegated_recovery']={'corrective_action':'synthetic fix','previous_execution_id':'old','evidence':self.doc('failure.json',{'synthetic':True})};self.check()
        self.data['entries']['old']['state']='running';self.data['entries']['old']['reserved_gpu_seconds']=1200
        with self.assertRaises(ResourceError):self.check()
    def test_readiness_cannot_claim_hardware_pass_or_bypass_gate(self):
        for group in ['A','B','C']:
            cfg=configurations()[group]
            with self.assertRaises(ValueError):validate_configuration(cfg,group,executing=True)
            with self.assertRaises(PermissionError):load_runtime({},cfg,{},None,readiness=True)

if __name__=='__main__':unittest.main()
