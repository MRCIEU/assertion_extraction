"""Model-free integration boundary regressions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from schema_study.extraction.integrated_prompt import INSTRUCTIONS, PROMPT_VERSION
from schema_study.design.joint_contract import SYSTEM, SELECTION_RULE
from schema_study.execution.resource_contract import ResourceError,validate_approval,validate_proposal,digest
from schema_study.execution.slurm_accounting import allocated_cost
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.runtime_binding import integrate,IntegratedBinding
from test_resource_accounting import fixture,proposal,resign,snapshot,accounting,NOW,CREATED

class IntegrationTests(unittest.TestCase):
    def test_shared_budget_profile_binds_each_exact_smoke_mode(self):
        from schema_study.execution.runtime_binding import profile_resources
        profile={'resources_by_mode':{'inference_smoke':{'gpus':1,'walltime_seconds':1200},'lora_smoke':{'gpus':1,'walltime_seconds':2700}}}
        self.assertEqual(profile_resources(profile,'inference_smoke')['walltime_seconds'],1200)
        self.assertEqual(profile_resources(profile,'lora_smoke')['walltime_seconds'],2700)
        with self.assertRaises(ValueError):profile_resources(profile,'inference')
        with self.assertRaises(ValueError):profile_resources(dict(profile,resources={}), 'lora_smoke')

    def test_explicit_prompt_revision(self):
        self.assertNotEqual(INSTRUCTIONS,SYSTEM)
        self.assertNotIn(SELECTION_RULE,INSTRUCTIONS)
        self.assertIn('not supplied',INSTRUCTIONS)
        self.assertEqual(PROMPT_VERSION,'joint-inferable/2.0.0')

    def test_disabled_plan_blocks_before_assets(self):
        path=Path(__file__).resolve().parents[1]/'configs/execution/inference_smoke.disabled.json'
        with patch('schema_study.extraction.prepared_qwen.load_verified_model',side_effect=AssertionError('No model')):
            with self.assertRaisesRegex(ValueError,'disabled'):integrate(json.loads(path.read_text()),{})

    def test_load_requires_every_gate(self):
        for missing in ('claimed','assets_validated','allocation_validated','task_validated'):
            binding=IntegratedBinding.__new__(IntegratedBinding)
            for key in ('claimed','assets_validated','allocation_validated','task_validated'):setattr(binding,key,key!=missing)
            with patch('schema_study.extraction.prepared_qwen.load_verified_model',side_effect=AssertionError('No model')):
                with self.assertRaisesRegex(ValueError,'gates'):binding.load_assets(training=False)

    def test_cpu_contract_cannot_authorise_gpu(self):
        with tempfile.TemporaryDirectory() as root:
            a,p,w,*_=fixture(Path(root));a.update(synthetic_cpu_only=True,max_gpus=0,total_gpu_seconds=0,max_walltime_seconds=600,validity_scope='synthetic-cpu-transaction-only')
            validate_approval(a,now=NOW)
            q=proposal(a,w)
            with self.assertRaises(ResourceError):validate_proposal(a,q,now=NOW)
            q['gpus']=0;resign(q);self.assertEqual(validate_proposal(a,q,now=NOW),0)
            a['conditions'][0]['dataset']='biored'
            with self.assertRaises(ResourceError):validate_approval(a,now=NOW)

    def test_cpu_scope_max_ten_minutes(self):
        with tempfile.TemporaryDirectory() as root:
            a,*_=fixture(Path(root));a.update(synthetic_cpu_only=True,max_gpus=0,total_gpu_seconds=0,max_walltime_seconds=601,validity_scope='synthetic-cpu-transaction-only')
            with self.assertRaises(ResourceError):validate_approval(a,now=NOW)

    def test_cpu_settlement_requires_explicit_cpu_scope_and_evidence(self):
        from schema_study.execution.resource_contract import timestamp
        row=accounting('synthetic',gpus=None,requested_gpus=None,allocated_tres={'cpu':'1','mem':'1024M'})
        self.assertIsNone(allocated_cost(row,now=timestamp(NOW)))
        self.assertEqual(allocated_cost(row,now=timestamp(NOW),synthetic_cpu_only=True),0)
        row['allocated_gpus']=1
        with self.assertRaises(ResourceError):allocated_cost(row,now=timestamp(NOW),synthetic_cpu_only=True)

    def test_cpu_ledger_transaction_settles_zero(self):
        from schema_study.execution.resource_contract import timestamp
        with tempfile.TemporaryDirectory() as root:
            a,p,w,*_=fixture(Path(root));a.update(synthetic_cpu_only=True,max_gpus=0,total_gpu_seconds=0,max_walltime_seconds=600,validity_scope='synthetic-cpu-transaction-only')
            ledger=ResourceLedger(a['ledger_path'],a,p,w);ledger.initialize(now=CREATED);q=proposal(a,w);q['gpus']=0;resign(q)
            token=ledger.reserve(q,snapshot(),now=NOW)
            # Exercise durable recovery state without a scheduler side effect.
            with ledger._locked():
                state=ledger._load();state['entries'][q['execution_id']].update(state='submitting',execution_manifest_sha256='a'*64);ledger._save(state)
            ledger.bind_job(q['execution_id'],'123')
            row=accounting(token,gpus=None,requested_gpus=None,allocated_tres={'cpu':'1','mem':'1G'})
            result=ledger.reconcile(snapshot(records=[row]),now=NOW)
            self.assertEqual(result['completed_gpu_seconds'],0);self.assertEqual(result['states']['settled'],1);self.assertFalse(result['blocked'])

    def test_missing_cpu_allocation_does_not_settle(self):
        from schema_study.execution.resource_contract import timestamp
        row=accounting('x',gpus=None,requested_gpus=None,allocated_tres={})
        with self.assertRaises(ResourceError):allocated_cost(row,now=timestamp(NOW),synthetic_cpu_only=True)

if __name__=='__main__':unittest.main()

class CapabilityGateTests(unittest.TestCase):
    def test_cpu_probe_never_unlocks_research_profile(self):
        from schema_study.execution.resource_contract import validate_profile
        with tempfile.TemporaryDirectory() as root:
            a,p,w,*_=fixture(Path(root));p.update(ledger_locking_verified=False,comment_query_verified=False,synthetic_capability_probe=True)
            a['scheduler']['profile_sha256']=digest(p)
            with self.assertRaises(ResourceError):validate_profile(a,p)
            a.update(synthetic_cpu_only=True,max_gpus=0,total_gpu_seconds=0,max_walltime_seconds=600,validity_scope='synthetic-cpu-transaction-only')
            validate_approval(a,now=NOW);validate_profile(a,p)
            self.assertFalse(p['ledger_locking_verified']);self.assertFalse(p['comment_query_verified'])

    def test_training_bound_includes_targets(self):
        from schema_study.execution.resource_bridge import stage4c_fields
        with tempfile.TemporaryDirectory() as root:
            a,p,w,*_=fixture(Path(root));q=proposal(a,w,index=4)
            fields=stage4c_fields(q,'synthetic-token',a)
            self.assertEqual(fields['limits']['max_total_input_tokens'],q['input_tokens']+q['target_tokens'])

    def test_invalid_prediction_is_not_semantic_negative(self):
        from schema_study.semantics.integrated_semantics import prediction_adapter
        row={'candidate_id':'synthetic','condition':'E0/P0','population_id':'synthetic-population','schema_id':'synthetic-schema','request_id':'synthetic-request','status':'parse_failure','prediction':None,'execution':{'model':'synthetic','adapter':'none'}}
        self.assertEqual(prediction_adapter(row)['status'],'invalid')
        row.update(status='valid_negative',prediction={'relations':[]})
        self.assertEqual(prediction_adapter(row)['status'],'valid')

    def test_residual_and_native_denominators_include_failures(self):
        from schema_study.execution.integrated_acceptance import typing_breakdown
        cats=[{'label':'Known','residual':False},{'label':'Other','residual':True}]
        refs=[{'request_id':'r','candidate_id':'c','target':{'entity_a_type':'Known','entity_b_type':'Other','relations':[]}}]
        cs={'c':{'native_a':'ChemicalEntity','native_b':'GeneOrGeneProduct'}}
        result=typing_breakdown(refs,[],cats,cs)
        self.assertEqual(result['typing']['all']['arguments'],2)
        self.assertEqual(result['typing']['gold_non_residual']['accuracy'],0)
        self.assertEqual(result['residual_prediction']['fn'],1)
        self.assertEqual(result['typing']['native:CellLine']['arguments'],0)

class ParserIntegrationTests(unittest.TestCase):
    def binding(self):
        b=IntegratedBinding.__new__(IntegratedBinding)
        b.schema={'levels':[{'level_id':'E0','categories':[{'label':'Entity'}]}], 'predicate_levels':[{'level_id':'P0','categories':[{'label':'Relation'}]}]}
        return b

    def test_truncated_json_is_not_a_valid_negative(self):
        x=self.binding().classify_output({'condition':'E0/P0'},'{"entity_a_type":"Entity","entity_b_type":"Entity","relations":[]}',complete=False)
        self.assertEqual(x['status'],'incomplete_output');self.assertFalse(x['category_valid'])

    def test_wrong_shape_fails_format(self):
        x=self.binding().classify_output({'condition':'E0/P0'},'{}')
        self.assertFalse(x['format_valid']);self.assertFalse(x['category_valid'])

class ExposureDecompositionTests(unittest.TestCase):
    def test_population_absence_differs_from_zero_training_support(self):
        from schema_study.execution.integrated_acceptance import decompose_unexposed
        from schema_study.representation.hierarchy_audit import concept_key
        c={'entity_a_id':'a','entity_b_id':'b','native_a':'ChemicalEntity','native_b':'ChemicalEntity','gold_fine_relations':[]}
        schema={'levels':[{'level_id':'E0'}],'predicate_levels':[{'level_id':'P0','categories':[]}]}
        mapping={'E0':{concept_key(x,'ChemicalEntity'):'Seen' for x in ('a','b')}}
        rows=[{'condition':'E0/P0','kind':'entity','label':label,'training_support':0,'cause':'zero_training_support','shared_status':'unexposed_anywhere'} for label in ('Seen','Absent')]
        result=decompose_unexposed({'unexposed':rows},[c],schema,mapping)
        self.assertEqual(result['causes'],{'zero_training_support':1,'absent_from_principal_population':1})
        self.assertFalse(result['uses_held_out_labels_for_assignment'])


class SemanticIdentityTests(unittest.TestCase):
    def test_learning_settings_do_not_share_population_slot(self):
        from schema_study.semantics.integrated_semantics import semantic_condition_id,expected_slot
        zero={'model':'synthetic','adapter':'none'};sft={'model':'synthetic','adapter':'synthetic-adapter'}
        self.assertNotEqual(semantic_condition_id('E0/P0',zero),semantic_condition_id('E0/P0',sft))
        self.assertEqual(expected_slot('c','E0/P0','p','s',zero)['condition_id'],semantic_condition_id('E0/P0',zero))

class SubmissionTransactionTests(unittest.TestCase):
    def run_transaction(self, fail=False):
        import subprocess
        from types import SimpleNamespace
        from schema_study.execution.runtime_binding import submit
        events=[]
        class Ledger:
            def reserve(self,*args):events.append('reserve');return 'synthetic-token'
            def bind_execution_manifest(self,*args):events.append('manifest')
            def begin_submission(self,*args):events.append('intent')
            def bind_job(self,*args):events.append('job')
        binding=SimpleNamespace(ledger=Ledger(),proposal={},snapshot=lambda:{},profile={'scheduler_executables':{'sbatch':'/synthetic/sbatch'}})
        def scheduler(argv,**kwargs):
            events.append('scheduler')
            self.assertIn('--comment=synthetic-token',argv)
            self.assertNotIn('--test-only',argv)
            if fail:raise subprocess.TimeoutExpired('synthetic-sbatch',60)
            return SimpleNamespace(stdout='123\n')
        with tempfile.TemporaryDirectory() as root:
            manifest=Path(root)/'synthetic.json';manifest.write_text(json.dumps({'synthetic':False,'reservation_id':'synthetic-token','execution_id':'synthetic'}))
            with patch('schema_study.execution.runtime_binding.manifest_check'),patch('schema_study.execution.runtime_binding.file_checks',return_value={'approval':{}}),patch('schema_study.execution.runtime_binding.integrate',return_value=binding),patch('schema_study.execution.runtime_binding.sbatch_argv',return_value=['sbatch','--test-only','--no-requeue','/synthetic/script']),patch('schema_study.execution.runtime_binding.subprocess.run',side_effect=scheduler) as call:
                if fail:
                    with self.assertRaises(subprocess.TimeoutExpired):submit(manifest,Path(root),Path(root))
                else:self.assertEqual(submit(manifest,Path(root),Path(root))['job_id'],'123')
                self.assertEqual(call.call_count,1)
        return events

    def test_durable_intent_precedes_single_scheduler_call(self):
        self.assertEqual(self.run_transaction(),['reserve','manifest','intent','scheduler','job'])

    def test_uncertain_submission_has_no_retry_or_job_binding(self):
        self.assertEqual(self.run_transaction(fail=True),['reserve','manifest','intent','scheduler'])
