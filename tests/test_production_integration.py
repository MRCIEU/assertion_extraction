"""Synthetic, model-free production integration and lifecycle regressions."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from schema_study.execution.resource_contract import ResourceError, digest
from schema_study.extraction.efficiency_preparation import token_identity
from schema_study.design.joint_contract import identity, EXECUTION_FIELDS
from schema_study.execution.production_acceptance import cache_identity, compare_pairs, require_mode_acceptance
from schema_study.execution.production_execution import validate_wave, execute_units, execute_wave
from schema_study.execution.production_waves import pack_waves
from schema_study.execution.production_readiness import resume_proposal, continuity_proposal, measured_budget


def fixture():
    execution = {'model':'synthetic-model','adapter':'none','tokenizer':'synthetic-tokenizer','environment':'synthetic-environment'}
    rows = []; resources = []; units = []
    for i in range(4):
        messages = [{'role':'user','content':'synthetic '+str(i)}]
        rows.append({'request_id':str(i),'candidate_id':'synthetic-'+str(i), 'condition':'E0/P0',
            'messages':messages, 'prompt':messages[0]['content'], 'prompt_sha256':identity(messages),
            'schema_id':'synthetic-schema','population_id':'synthetic-population','prompt_version':'joint-inferable/2.0.0',
            'input_ids':[1,2,i+3],'input_tokens':3,'input_sha256':token_identity([1,2,i+3]),'max_new_tokens':8})
    for start in (0,2):
        uid = 'unit'+str(start); rr = rows[start:start+2]
        units.append({'planned_unit_id':uid,'request_ids':[r['request_id'] for r in rr],
                      'resource_item_ids':[r['request_id'] for r in rr],'mode':'uncached_b1'})
        resources.append({'unit_id':uid,'kind':'inference','identity':execution,'requests':2,'input_tokens':6,'output_tokens':16,
            'items':[{'item_id':r['request_id'],'input_tokens':3,'input_sha256':r['input_sha256'],'output_tokens_max':8,'target_tokens':0,
                      'condition':{'entity':'E0','predicate':'P0','dataset':'synthetic','split':'test','setting':'zero_shot'}} for r in rr]})
    spec = {'executable':True,'version':'production-wave-v1','purpose':'formal','execution_identity':execution,
            'cache_identity':cache_identity(execution,'immutable-synthetic-v1'),'model_epoch':'immutable-synthetic-v1',
            'stop_margin_seconds':60,'max_batch_seconds':10,'units':units}
    binding = SimpleNamespace(proposal={'identity':execution,'unit_ids':['unit0','unit2'],'requests':4,'input_tokens':12,'output_tokens':32},
                              workload={'units':resources}, plan={'mode':'inference','decoding':{'temperature':0,'max_new_tokens':8},'resources':{'walltime_seconds':600},'limits':{'max_sequence_tokens':30,'max_total_input_tokens':12,'max_total_output_tokens':32,'max_requests':4}})
    return binding, spec, rows


def result(mode, rows, prefix):
    return [{'request_id':r['request_id'],'raw':'{"entity_a_type":"Entity","entity_b_type":"Entity","relations":[]}',
             'generated_ids':[7,99], 'eos_token_ids':[99], 'finish_reason':'eos','prompt_tokens':3,'completion_tokens':2} for r in rows]


def metadata(row,mode):
    e={k:'synthetic' for k in EXECUTION_FIELDS}
    e.update(adapter_sha256=None,learning_setting='zero_shot',seed=13,token_ids_sha256=row['input_sha256'],production_mode=mode)
    return e


class ProductionTests(unittest.TestCase):
    def run_driver(self, folder, *, generate=result, remaining=lambda:600, spec=None):
        _, default, rows = fixture()
        return execute_units(spec or default,rows,output=Path(folder).resolve(),generate=generate,build_prefix=lambda ids:None,
            metadata=metadata,labels=lambda c:(['Entity'],['Relation']),remaining_seconds=remaining,observe=lambda:{'synthetic':True})

    def test_token_only_rows_hydrate_prompt_without_mutating_source(self):
        from schema_study.execution.production_execution import prepare_wave
        b,s,rows=fixture()
        for flag in ('claimed','assets_validated','allocation_validated'):setattr(b,flag,True)
        b.task={'production_wave':{},'rows':{},'population_id':'synthetic-population',
                'conditions':['E0/P0'],'prompt_version':'joint-inferable/2.0.0'}
        b.schema={'schema_id':'synthetic-schema'};b.tokenizer=object()
        rendered=[{'input_ids':r['input_ids'],'rendered_prompt':r.pop('prompt')} for r in rows]
        before=copy.deepcopy(rows)
        with patch('schema_study.execution.production_execution.read_bound',side_effect=[s,rows]),patch('schema_study.extraction.prepared_qwen.render_tokens',side_effect=rendered):
            prepared=prepare_wave(b)
        self.assertTrue(b.task_validated);self.assertEqual(rows,before)
        self.assertEqual([r['prompt'] for r in prepared],[r['rendered_prompt'] for r in rendered])
        self.assertEqual([r['input_ids'] for r in prepared],[r['input_ids'] for r in before])
        for corrupt in ('prompt','input_sha256','input_tokens'):
            altered=copy.deepcopy(before);altered[0][corrupt]='changed'
            with patch('schema_study.execution.production_execution.read_bound',side_effect=[s,altered]),patch('schema_study.extraction.prepared_qwen.render_tokens',side_effect=rendered):
                with self.assertRaises(ResourceError):prepare_wave(b)

    def test_units_publish_independently_with_tokens_and_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_driver(d)
            progress=json.loads((Path(d)/'progress.PRIVATE.json').read_text())
            self.assertEqual(progress['accepted_unit_ids'],['unit0','unit2'])
            self.assertEqual(progress['unfinished_resource_item_ids'],[])
            row=json.loads((Path(d)/'unit-000000/row-000000.PRIVATE.json').read_text())
            self.assertEqual(row['generated_ids'],[7,99]);self.assertEqual(row['eos_token_ids'],[99])
            self.assertTrue((Path(d)/'unit-000001/acceptance.PRIVATE.json').is_file())

    def test_interruption_preserves_completed_unit_and_partial_rows(self):
        calls=[]
        def broken(mode,rows,prefix):
            calls.append(rows[0]['request_id'])
            if len(calls)==4:raise InterruptedError('synthetic signal')
            return result(mode,rows,prefix)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(InterruptedError):self.run_driver(d,generate=broken)
            p=json.loads((Path(d)/'progress.PRIVATE.json').read_text())
            self.assertEqual(p['unfinished_resource_item_ids'],['3'])
            self.assertEqual(p['accepted_unit_ids'],['unit0'])
            self.assertTrue((Path(d)/'unit-000001/row-000000.PRIVATE.json').exists())
            self.assertEqual(len(calls),4)

    def test_deadline_does_not_start_another_batch(self):
        values=iter([600,600,65])
        with tempfile.TemporaryDirectory() as d:
            self.run_driver(d,remaining=lambda:next(values))
            p=json.loads((Path(d)/'progress.PRIVATE.json').read_text())
            self.assertEqual(p['accepted_unit_ids'],['unit0']);self.assertEqual(p['unfinished_resource_item_ids'],['2','3'])

    def test_correspondence_failure_preserves_no_misattributed_rows(self):
        _,spec,_=fixture();spec['units'][0]['mode']='uncached_b2'
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ResourceError):self.run_driver(d,spec=spec,generate=lambda m,r,p:list(reversed(result(m,r,p))))
            p=json.loads((Path(d)/'progress.PRIVATE.json').read_text())
            self.assertEqual(p['unfinished_resource_item_ids'],['0','1','2','3'])

    def test_wave_validation_and_disabled_optimization(self):
        b,s,rows=fixture();validate_wave(b,s,rows)
        s['units'][0]['mode']='uncached_b2'
        with self.assertRaises(ResourceError):validate_wave(b,s,rows)
        s['units'][0]['mode']='uncached_b1';rows[0]['input_ids']=[9]
        with self.assertRaises(ValueError):validate_wave(b,s,rows)

    def test_missing_gates_never_reaches_neural_import(self):
        b,s,rows=fixture()
        with self.assertRaises(ResourceError):execute_wave(b,rows,'/unused',allocation_deadline=0)
        for flag in ('claimed','assets_validated','allocation_validated','task_validated'):setattr(b,flag,True)
        b.loaded=False;b.proposal['output_destination']='/synthetic/approved'
        with self.assertRaises(ResourceError):execute_wave(b,rows,'/unapproved',allocation_deadline=0)

    def test_one_model_load_per_claimed_allocation(self):
        from schema_study.execution.runtime_binding import IntegratedBinding
        b=IntegratedBinding.__new__(IntegratedBinding)
        for flag in ('claimed','assets_validated','allocation_validated','task_validated'):setattr(b,flag,True)
        b.loaded=False;b.plan={'mode':'inference','resources':{'gpus':1}};b.proposal={'identity':{'adapter':'none'}}
        b.refs={'approval':{},'model':{}};b.tokenizer='synthetic-tokenizer'
        stub=SimpleNamespace(to=lambda device:None)
        with patch('schema_study.execution.runtime_binding.validate_approval'),patch('schema_study.execution.runtime_binding.manifest_check'),patch('schema_study.extraction.prepared_qwen.load_verified_model',return_value={'model':stub}) as load:
            self.assertIs(b.load_assets(training=False)[0],stub)
            with self.assertRaises(ValueError):b.load_assets(training=False)
            self.assertEqual(load.call_count,1)

    def test_hard_kill_recovery_uses_durable_rows_without_retry(self):
        from schema_study.execution.production_execution import recover_partial
        _,spec,_=fixture()
        with tempfile.TemporaryDirectory() as d:
            self.run_driver(d)
            (Path(d)/'progress.PRIVATE.json').unlink()  # Synthetic missing final progress.
            recovered=recover_partial(d,spec)
            self.assertEqual(recovered['completed_resource_item_ids'],['0','1','2','3'])
            self.assertFalse(recovered['automatic_retry'])

    def test_unaccounted_prefix_build_rejected(self):
        b,s,rows=fixture();u=s['units'][0];u.update(mode='prefix_b1',prefix_ids=[1,2],prefix_group=token_identity([1,2]))
        with self.assertRaises(ResourceError):validate_wave(b,s,rows)


class PairTests(unittest.TestCase):
    def records(self):
        from schema_study.execution.formal_acceptance import ledger_record
        _,s,rows=fixture();out=[]
        for row,res in zip(rows,result(None,rows,None)):
            ref={k:row[k] for k in ('request_id','candidate_id','condition','schema_id','population_id','prompt_sha256','prompt_version')}
            out.append(ledger_record(row,ref,res,metadata(row,'uncached_b1'),['Entity'],['Relation']))
        return s,out

    def test_exact_acceptance_distinguishes_numerical_only_and_synthetic(self):
        s,a=self.records()
        r=compare_pairs(a,a,expected_ids=[x['request_id'] for x in a],mode='uncached_b2',identity=s['cache_identity'],measurements={},synthetic=True,numerical_diagnostics={'max_abs_logit_delta':0.001})
        self.assertTrue(r['exact_outputs_equal']);self.assertFalse(r['accepted']);self.assertTrue(r['numerical_changes_without_output_changes'])
        with self.assertRaises(ResourceError):require_mode_acceptance('uncached_b2',s['cache_identity'],r)

    def test_same_parsed_prediction_cannot_hide_different_tokens(self):
        s,a=self.records();b=copy.deepcopy(a);b[0]['generated_ids'][0]=8
        r=compare_pairs(a,b,expected_ids=[x['request_id'] for x in a],mode='prefix_b1',identity=s['cache_identity'],measurements={},synthetic=True)
        self.assertFalse(r['exact_outputs_equal']);self.assertEqual(r['differences'][0]['fields'],['generated_ids'])

    def test_adapter_and_model_epoch_cannot_inherit_acceptance(self):
        s,_=self.records();r={'version':'production-paired-acceptance-v1','accepted':True,'synthetic':False,'exact_outputs_equal':True,'differences':[], 'mode':'prefix_b1','cache_identity':s['cache_identity']}
        for field in ('adapter','model_epoch','positions','environment'):
            with self.subTest(field=field),self.assertRaises(ResourceError):
                require_mode_acceptance('prefix_b1',{**s['cache_identity'],field:'changed'},r)


class PackingTests(unittest.TestCase):
    def units(self):
        _,s,_=fixture();units=[];measure={}
        for i in range(4):
            u={'planned_unit_id':str(i),'execution_identity':s['execution_identity'],'token_sequence_identity':'synthetic','mode':'prefix_b1',
               'request_ids':[str(i)],'prefix_group':'synthetic-prefix'}
            units.append(u);measure[str(i)]={'accepted':True,'mode':'prefix_b1','evidence_sha256':'synthetic-evidence','execution_identity':u['execution_identity'],
                'token_sequence_identity':'synthetic','load_seconds':20,'generation_seconds':15,'publication_seconds':1,'prefix_build_seconds':5,'cache_copy_seconds':1}
        return units,measure

    def test_multiple_units_one_load_one_prefix_build(self):
        u,m=self.units();r=pack_waves(u,m,allocation_limit_seconds=180,planning_margin=1,stop_margin_seconds=60)
        self.assertEqual(len(r['waves']),1);self.assertEqual(r['waves'][0]['measured_seconds'],93)
        self.assertEqual(r['waves'][0]['request_ids'],['0','1','2','3'])

    def test_no_omission_for_missing_or_oversized(self):
        u,m=self.units();del m['1'];m['2']['generation_seconds']=1000
        r=pack_waves(u,m,allocation_limit_seconds=180,planning_margin=1,stop_margin_seconds=60)
        self.assertEqual([x for w in r['waves'] for x in w['unit_ids']],['0','1','2','3'])
        self.assertEqual(r['waves'][1]['state'],'awaiting_measurement')
        self.assertIn('oversized',r['waves'][2]['state'])

    def test_adapter_split_and_exact_measurement_binding(self):
        u,m=self.units();u[2]['execution_identity']={**u[2]['execution_identity'],'adapter':'actual-synthetic-adapter'}
        with self.assertRaises(ResourceError):pack_waves(u,m,allocation_limit_seconds=180,planning_margin=1,stop_margin_seconds=60)
        m['2']['execution_identity']=u[2]['execution_identity']
        r=pack_waves(u,m,allocation_limit_seconds=180,planning_margin=1,stop_margin_seconds=60)
        self.assertEqual(len(r['waves']),3)
        m['0']['mode']='uncached_b1'
        with self.assertRaises(ResourceError):pack_waves(u,m,allocation_limit_seconds=180,planning_margin=1,stop_margin_seconds=60)


class ReadinessTests(unittest.TestCase):
    def test_explicit_build_items_do_not_claim_generation_output(self):
        from test_bp1_execution import fixture as plan_fixture
        from schema_study.execution.bp1_execution import manifest_check
        p=plan_fixture();p.update(mode='inference',production_contract='production-wave-v1')
        p['limits'].update(max_requests=147,prefix_build_requests=3,max_new_tokens=384,max_total_output_tokens=55296)
        manifest_check(p)
        p['limits']['prefix_build_requests']=0
        with self.assertRaises(ValueError):manifest_check(p)

    def test_resume_restoration_is_exact_but_trajectory_has_predeclared_tolerance(self):
        from schema_study.execution.production_readiness import compare_resume
        p=resume_proposal([100000,150000,205624],'a'*64)
        saved={k:'synthetic-digest' for k in p['restore_exact']};saved.update(process_id=1,scheduler_horizon=1171)
        restored={**saved,'process_id':2,'adapter_attachment_count':1}
        a={k:[1.,2.] for k in ('loss','adapter_and_updates','optimizer_moments')}
        b={k:[1.000001,2.000001] for k in a}
        self.assertTrue(compare_resume(a,b,saved,restored,p)['passed'])
        restored['cuda_rng']='changed'
        self.assertFalse(compare_resume(a,b,saved,restored,p)['passed'])
        restored['adapter_attachment_count']=2
        with self.assertRaises(ResourceError):compare_resume(a,b,saved,restored,p)

    def test_resume_repeated_work_and_full_horizon(self):
        r=resume_proposal([100000,150000,205624],'a'*64)
        self.assertEqual(r['total_training_tokens'],911248);self.assertEqual(r['total_presentations'],96)
        self.assertEqual(r['allocations'],1);self.assertEqual(r['processes'],3)
        self.assertEqual(r['standalone_throughput_steps'],0)
        self.assertEqual(r['throughput_measurement_segment'],'uninterrupted_reference')
        self.assertFalse(r['cross_allocation_verified']);self.assertFalse(r['cross_node_verified'])
        self.assertEqual(r['load_count'],3)
        self.assertTrue(all(x['scheduler_horizon']==1171 for x in r['segments']))
        self.assertFalse(r['executable']);self.assertIsNone(r['budget_gpu_seconds'])
        with self.assertRaises(ResourceError):resume_proposal([1,2,3],'a'*64)

    def test_unknown_measurements_never_become_5400(self):
        r=measured_budget({},margin=1.25);self.assertIsNone(r['gpu_seconds']);self.assertFalse(r['approved'])

    def test_ledger_extension_preserves_history_and_open_reservations(self):
        oldwork={'synthetic':'old'};newwork={'synthetic':'new'}
        a={'approval_id':'smoke','budget_id':'smoke','project_id':'same','ledger_path':'/synthetic/canonical.json','matrix_sha256':digest(oldwork),'total_gpu_seconds':3900}
        b={**a,'approval_id':'profile','budget_id':'profile','matrix_sha256':digest(newwork)}
        ledger={'version':'resource-ledger-v2','approval_sha256':digest(a),'project_id':'same', 'entries':{'done':{'state':'settled','actual_gpu_seconds':125},'held':{'state':'accounting_wait','reserved_gpu_seconds':900}},'events':[{'synthetic':True}], 'receipts':{'kept':True},'blocked':['pending-accounting']}
        original=copy.deepcopy(ledger)
        r=continuity_proposal(ledger,a,b,old_workload=oldwork,new_workload=newwork)
        self.assertEqual(r['preserve'],original);self.assertEqual(ledger,original)
        self.assertEqual(r['completed_gpu_seconds'],125);self.assertEqual(r['outstanding_gpu_seconds'],900)
        self.assertEqual(r['old_phase_budget_unchanged'],3900);self.assertFalse(r['executable'])
        with self.assertRaises(ResourceError):continuity_proposal(ledger,a,{**b,'budget_id':'smoke'},old_workload=oldwork,new_workload=newwork)

    def test_existing_v2_rejects_replacement_approval(self):
        from test_resource_accounting import fixture as resource_fixture, NOW
        from schema_study.execution.resource_ledger import ResourceLedger
        with tempfile.TemporaryDirectory() as d:
            a,p,w,*_=resource_fixture(Path(d));ledger=ResourceLedger(a['ledger_path'],a,p,w);ledger.initialize(now=NOW)
            changed={**a,'approval_id':'replacement'}
            other=ResourceLedger(a['ledger_path'],changed,p,w)
            with self.assertRaises(ResourceError):other._load()


if __name__ == '__main__':unittest.main()
