"""Synthetic profiling scope, no model or scheduler operations."""
import copy
import unittest
from schema_study.execution.inference_profiling import operations,larger_batch_eligible,exact_results
from schema_study.extraction.efficiency_preparation import token_batch,token_identity
from schema_study.execution.resource_contract import ResourceError,digest
from schema_study.execution.resource_phases import frozen_retry_key,bundle
from schema_study.execution.work_package_authority import validate_derived_attempt
from test_work_package_authority import DelegationTests,NOW,CREATED

class ProfileTests(unittest.TestCase):
    def test_fixed_operations_and_warmups(self):
        rows=[{'request_id':str(i*16+j),'condition':c} for i,c in enumerate(('E2/P3','E4/P3','E5/P3')) for j in range(16)]
        a,b=operations(rows,'A'),operations(rows,'B')
        self.assertEqual(sum(len(o['request_ids']) for o in a),235)
        self.assertEqual(sum(len(o['request_ids']) for o in a if o['kind']=='warmup'),43)
        self.assertEqual(sum(o['kind']=='prefix_build' for o in b),3)
        self.assertEqual(sum(len(o['request_ids']) for o in b),54)
        self.assertEqual([o['request_ids'] for o in b if o['experiment']=='EX4'],[['0','1'],['16','17'],['32','33']])
        self.assertEqual(len({o['operation_id'] for o in a+b}),len(a+b))
    def test_larger_batches_require_both_equivalence_headroom_and_gain(self):
        previous={'complete':True,'exact_reference':True,'peak_allocated_bytes':18*1024**3,'batch_size':2,'seconds':10}
        self.assertTrue(larger_batch_eligible(previous,{'seconds':20},16*1024**3,24*1024**3,4))
        self.assertFalse(larger_batch_eligible(previous,{'seconds':10},16*1024**3,24*1024**3,4))
        self.assertFalse(larger_batch_eligible(previous,{'seconds':20},16*1024**3,24*1024**3,8))
        previous['exact_reference']=False
        self.assertFalse(larger_batch_eligible(previous,{'seconds':20},16*1024**3,24*1024**3,4))
    def test_equivalent_invalid_outputs_stay_invalid(self):
        row={'request_id':'synthetic','input_sha256':'s','generated_ids':[1,2],'raw':'invalid','finish_reason':'eos','completion_tokens':2,'prompt_tokens':3,'validation':{'category_valid':False}}
        self.assertTrue(exact_results([row],[copy.deepcopy(row)]))
        other=copy.deepcopy(row);other['generated_ids']=[1,3]
        self.assertFalse(exact_results([row],[other]))
    def test_batch_eight_explicit_and_left_padded(self):
        rows=[{'request_id':str(i),'input_ids':list(range(i+1)),'input_tokens':i+1,'input_sha256':token_identity(list(range(i+1))),'max_new_tokens':3} for i in range(8)]
        with self.assertRaises(ValueError):token_batch(rows,0,12)
        batch=token_batch(rows,0,12,max_batch_size=8)
        self.assertEqual(batch['attention_mask'][0],[0]*7+[1])
        with self.assertRaises(ValueError):token_batch(rows,0,12,max_batch_size=16)

class WP2AuthorityTests(unittest.TestCase):
    def setUp(self):
        self.base=DelegationTests();self.base.setUp();b=self.base
        self.data=b.data;self.a=b.a;self.profile=b.profile;self.work=b.work;self.q=b.q
        project=self.data['project_approval'];project['total_gpu_seconds']=21600
        envelope=b.write('wp2-envelope.json',{'state':'approved','maximum_additional_gpu_seconds':14400})
        project['work_package_resource_envelopes']=[envelope]
        resource=self.profile['compatible_resources_by_mode']['inference_smoke']['rtx3090']
        resource.update(account='approved-project',partition='gpu',gres='gpu:rtx_3090:1',walltime_seconds=3600)
        self.profile['compatible_resources_by_mode']['inference']={'rtx3090':resource}
        self.grant={'version':'wp2a-delegated-authority-v1','state':'approved','work_package_id':'WP2A','authority':'synthetic',
            'project_id':self.a['project_id'],'ledger_path':self.a['ledger_path'],'project_ceiling':21600,
            'maximum_additional_gpu_seconds':14400,'maximum_attempts_per_logical_workload':2,
            'valid_from':CREATED,'valid_until':self.a['valid_until'],'specification':b.grant['source'],
            'institutional_permission_confirmed':True,'resource_envelope':envelope,
            'permitted_profile_sha256':[digest(self.profile)],'frozen_units':{b.unit['unit_id']:frozen_retry_key(b.unit)},
            'scientific_identity':{k:v for k,v in self.q['identity'].items() if k!='repository_commit'},
            'unit_logical_workloads':{b.unit['unit_id']:'EX1'},'maximum_input_tokens':1000000,'maximum_output_tokens':1000000}
        self.a['delegated_work_package']=b.write('wp2-grant.json',self.grant)
        self.a['scheduler']['profile_sha256']=digest(self.profile)
        self.q.update(logical_workloads=['EX1'],walltime_seconds=3600,retry_of=[])
    def tearDown(self):self.base.tearDown()
    def validate(self):return validate_derived_attempt(self.data,self.a,self.profile,self.work,self.q,now=NOW)
    def prior(self,name,cost,state='reserved',logical='EX1'):
        phase=digest(self.a);self.data['phases'][phase]=bundle(self.a,self.profile,self.work)
        self.data['entry_phases'][name]=phase
        self.data['entries'][name]={'proposal':dict(self.q,logical_workloads=[logical]),'state':state,
            'actual_gpu_seconds':cost,'reserved_gpu_seconds':cost,'accounting':{'state':'FAILED'}}
    def test_cross_allocation_budget(self):
        self.validate();self.prior('other',10800,logical='EX3');self.validate()
        self.data['entries']['other']['reserved_gpu_seconds']=10801
        with self.assertRaisesRegex(ResourceError,'aggregate'):self.validate()
    def test_settled_actual_replaces_maximum(self):
        self.prior('other',50,state='settled',logical='EX3');self.data['entries']['other']['reserved_gpu_seconds']=14400
        self.validate()
    def test_no_third_attempt_and_no_uncorrected_second(self):
        self.prior('first',50,state='settled')
        with self.assertRaisesRegex(ResourceError,'corrective'):self.validate()
        self.a['delegated_recovery']={'previous_execution_id':'first','corrective_action':'synthetic fix','evidence':self.base.write('fix2.json',{})}
        self.validate();self.prior('second',50,state='settled')
        with self.assertRaisesRegex(ResourceError,'attempt limit'):self.validate()
    def test_scientific_change_and_expiry_fail_closed(self):
        self.work['units'][0]['items'][0]['input_sha256']='changed'
        with self.assertRaisesRegex(ResourceError,'frozen'):self.validate()
        with self.assertRaisesRegex(ResourceError,'expiry'):
            validate_derived_attempt(self.data,self.a,self.profile,self.work,self.q,now='2031-01-01T00:00:00+00:00')

if __name__=='__main__':unittest.main()
