"""Synthetic, model-free WP-F1P contracts. No research data or scheduler access."""
import copy
import math
import tempfile
from pathlib import Path
import unittest
from schema_study.execution.resource_contract import digest, ResourceError
from schema_study.extraction.joint_extraction import configurations
from schema_study.execution.experiment_waves import (build_plan, ready_nodes, estimate_costs, pack_allocations,
    resource_projection, reusable_development, reporting_snapshot, semantic_frame, semantic_union_readiness,
    COUNTS, SPLITS, normalise_condition_binding)

def fixture():
    cfg=configurations();matrix=[];work=[];ops=[];stats={'encoder_by_condition':{}}
    for g in 'ABC':
        for e in range(6):
            for p in range(4):
                cid=f'synthetic.{g}.E{e}.P{p}';cell=f'E{e}/P{p}'
                c={'condition_id':cid,'group':g,'granularity':cell,'entity_level':f'E{e}','predicate_level':f'P{p}',
                   'protocol_sha256':'a'*64,'model_revision':cfg[g]['scientific']['revision'],'seed':13 if g!='A' else None}
                matrix.append(c);training=None
                if g!='A':
                    epochs=cfg[g]['scientific']['epochs']
                    training={'epochs':epochs,'training_examples':18725*epochs,'optimizer_steps':1171*epochs,
                              'training_forward_tokens':18725*epochs*100,'development_selection_forward_examples':6007*epochs if g=='C' else 0,
                              'development_selection_forward_tokens':6007*epochs*100 if g=='C' else 0}
                def ev(s):return {'split':s,'examples':COUNTS[s],'processed_input_tokens':COUNTS[s]*100,'output_tokens_bound':None if g!='C' else 0}
                work.append({'condition_id':cid,'group':g,'configuration_sha256':digest(cfg[g]),'training':training,
                             'formal_evaluation':[ev(s) for s in SPLITS],'development_reporting_evaluation':[ev('biored/dev')] if g!='A' else []})
                for mode,split in [('evaluate','test'),('evaluate','bc8')]+([('train',None),('evaluate','dev')] if g!='A' else []):
                    ops.append({'operation_id':cid+'.'+mode+'.'+str(split),'mode':mode,'split':split,'condition_id':cid,'group':g,
                                'condition_sha256':digest(c),'config_sha256':digest(cfg[g])})
                stats['encoder_by_condition'][cell]={s:{'window_counts':{'total':n*3}} for s,n in COUNTS.items()}
    w={'matrix_sha256_canonical':digest(matrix),'token_statistics_sha256_canonical':digest(stats),'conditions':work}
    return matrix,w,cfg,ops,stats

def receipt_set(plan,waves=(1,)):
    rr=[];cc=[]
    for row in plan['conditions']:
        if row['wave'] not in waves:continue
        cid=row['condition']['condition_id']
        if row['checkpoint_required']:cc.append({'condition_id':cid,'accepted':True,'artifact_sha256':digest(cid),'selection_rule':row['checkpoint_selection']})
        for split in row['required_splits']:
            rr.append({'condition_id':cid,'split':split,'accepted':True,'complete_population':True,'purpose':'formal_execution','synthetic':False,
                       'matrix_sha256':plan['matrix_sha256'],'configuration_sha256':row['configuration_sha256'],'candidate_count':COUNTS[split],
                       'checkpoint_sha256':digest(cid),'evidence_sha256':'c'*64,'population_sha256':digest(split)})
    return rr,cc

class PlanningTests(unittest.TestCase):
    def setUp(self):self.args=fixture();self.plan=build_plan(*self.args)

    def test_counts_graph_and_training_lifecycle(self):
        self.assertEqual([len(w['condition_ids']) for w in self.plan['waves']],[3,24,45])
        self.assertEqual(self.plan['totals']['formal_evaluation_instances'],2366280)
        self.assertEqual(self.plan['totals']['C_epoch_development_instances'],1441680)
        self.assertEqual(sum(n['kind']=='development_selection' for n in self.plan['nodes']),240)
        self.assertEqual(sum(n['kind']=='independent_original_base' for n in self.plan['nodes']),48)
        self.assertFalse(any(n['executable'] for n in self.plan['nodes']))
        comp=next(c for c in self.plan['components'] if c['group']=='C' and c['kind']=='epoch_development')
        self.assertEqual(comp['encoder_window_calls'],3*6007*10)

    def test_missing_condition_or_schedule_rejected(self):
        for index in (0,3):
            args=copy.deepcopy(self.args);args[index].pop()
            with self.assertRaises(ResourceError):build_plan(*args)
        args=copy.deepcopy(self.args);args[1]['conditions'][24]['training']['optimizer_steps']-=1
        with self.assertRaises(ResourceError):build_plan(*args)

    def test_compact_condition_digest_migration_is_scientifically_exact(self):
        row=self.args[0][0];full={**row,'bundle':{'sha256':'d'*64},'splits':['test','bc8']}
        op=copy.deepcopy(self.args[3][0]);before=copy.deepcopy(op)
        correction=normalise_condition_binding(op,row,full)
        self.assertEqual(op['condition_sha256'],digest(full));self.assertTrue(correction['scientific_fields_unchanged'])
        self.assertEqual(correction['original_operation_sha256'],digest(before))
        self.assertIsNone(normalise_condition_binding(op,row,full))
        with self.assertRaises(ResourceError):normalise_condition_binding(op,row,{**full,'model_revision':'changed'})

    def test_ready_track_does_not_wait_for_others_or_wave(self):
        cid='synthetic.A.E5.P0';deps=[cid+'.inputs','formal.resource_envelope','storage.retention','A.assets','A.inference_hardware']
        self.assertIn(cid+'.evaluate.test',ready_nodes(self.plan,[],deps))
        self.assertNotIn('synthetic.B.E5.P0.evaluate.test',ready_nodes(self.plan,[],deps))
        self.assertNotIn(cid+'.evaluate.test',ready_nodes(self.plan,[],deps[:-1]))

    def test_null_costs_and_no_old_bf16_guess(self):
        costs=estimate_costs(self.plan)
        self.assertTrue(all(x['central_gpu_hours'] is None for x in costs['components']))
        self.assertIsNone(costs['maximum_reservation_gpu_seconds'])

    def test_measured_rates_condition_and_model_bound(self):
        row=next(x for x in self.plan['conditions'] if x['condition']['group']=='C');cid=row['condition']['condition_id']
        profile={'format':'formal-measurement-v1','group':'C','operation':'inference','status':'MEASURED','synthetic':False,
                 'execution_identity':{'synthetic_runtime':'C-fp32'},'evidence_sha256':'a'*64,'environment_sha256':'b'*64,'effective_config_sha256':'c'*64,
                 'job_id':'999999','hardware_validated':True,'initialisation_seconds':5,'peak_memory_mib':1000}
        binding={**profile,'runtime_identity':{'gpu':'synthetic'}}
        rec={'profile':profile,'runtime_identity':binding['runtime_identity'],'condition_ids':[cid],'measured_condition_ids':[cid],
             'scientific_configuration_sha256':row['scientific_configuration_sha256'],'model_revision':row['condition']['model_revision'],
             'rates':{'biored/test':{s:{'basis':'encoder_window_calls','seconds_per_unit':rate,'timing_scope':'compute_only'} for s,rate in [('central',.1),('conservative',.2)]}}}
        result=estimate_costs(self.plan,[rec],{'C:inference':binding})
        value=next(x for x in result['components'] if x['condition_id']==cid and x['kind']=='biored/test')
        self.assertAlmostEqual(value['central_gpu_hours'],6275*3*.1/3600)
        rec['model_revision']='wrong'
        with self.assertRaises(ResourceError):estimate_costs(self.plan,[rec],{'C:inference':binding})

    def test_interim_stages_missing_not_zero_and_checkpoint(self):
        empty=reporting_snapshot(self.plan,elapsed_hours=24)
        self.assertEqual(empty['state'],'technical_progress');self.assertIsNone(empty['missing_metrics']);self.assertTrue(empty['report_due_at_24h'])
        rr,cc=receipt_set(self.plan)
        self.assertEqual(reporting_snapshot(self.plan,rr,cc)['state'],'wave1_native')
        self.assertEqual(reporting_snapshot(self.plan,rr,[])['state'],'technical_progress')
        rr,cc=receipt_set(self.plan,(1,2));self.assertEqual(reporting_snapshot(self.plan,rr,cc)['state'],'wave12_axes')
        rr,cc=receipt_set(self.plan,(1,2,3));out=reporting_snapshot(self.plan,rr,cc)
        self.assertEqual(out['state'],'full_factorial');self.assertFalse(out['final_project_report_complete'])
        rr[0]['complete_population']=False
        self.assertFalse(reporting_snapshot(self.plan,rr,cc)['full_conventional_matrix_complete'])

    def test_wrong_checkpoint_population_and_synthetic(self):
        rr,cc=receipt_set(self.plan);rr[-1]['checkpoint_sha256']='wrong'
        with self.assertRaises(ResourceError):reporting_snapshot(self.plan,rr,cc)
        rr,cc=receipt_set(self.plan);rr[0]['candidate_count']-=1
        with self.assertRaises(ResourceError):reporting_snapshot(self.plan,rr,cc)
        rr,cc=receipt_set(self.plan)
        for r in rr:r['synthetic']=True
        self.assertEqual(reporting_snapshot(self.plan,rr,cc)['complete_conditions'],[])

    def test_semantic_union_cannot_freeze_early(self):
        self.assertEqual(semantic_frame(self.plan)['scientific_condition_slots'],72)
        rr,cc=receipt_set(self.plan)
        self.assertFalse(semantic_union_readiness(self.plan,'biored/test',rr,cc)['may_freeze_observed_positive_union'])
        rr,cc=receipt_set(self.plan,(1,2,3))
        self.assertTrue(semantic_union_readiness(self.plan,'biored/test',rr,cc)['may_freeze_observed_positive_union'])

    def test_development_reuse_requires_full_exact_record(self):
        expected={k:'a'*64 for k in ('condition_id','checkpoint_sha256','dataset_sha256','population_sha256','configuration_sha256','evaluation_contract_sha256')}
        scalar={'score':.7,'accepted':True};self.assertFalse(reusable_development(scalar,expected))
        full={**expected,'accepted':True,'complete_population':True,'full_joint_metrics':True,'prediction_inventory_sha256':'b'*64}
        self.assertTrue(reusable_development(full,expected));full['checkpoint_sha256']='c'*64
        self.assertFalse(reusable_development(full,expected))

    def test_existing_report_uses_four_state_contract(self):
        from schema_study.analysis.condition_comparisons import generate_report
        from test_formal_evaluation_v2 import schema
        with tempfile.TemporaryDirectory(prefix='synthetic-waves-') as root:
            out=generate_report(self.args[0],[],schema(),Path(root)/'empty',planning_plan=self.plan,bootstrap_replicates=2,elapsed_hours=24)
            self.assertEqual(out['reporting_state'],'technical_progress')
            self.assertFalse(out['full_conventional_matrix_complete'])
            rr,cc=receipt_set(self.plan)
            with self.assertRaises(ValueError):
                generate_report(self.args[0],[],schema(),Path(root)/'forged-completion',planning_plan=self.plan,
                                reporting_receipts=rr,checkpoint_receipts=cc,bootstrap_replicates=2)

    def test_packing_load_reuse_identity_overheads_and_budget(self):
        units=[{'unit_id':str(i),'execution_identity':{'model':'synthetic','adapter':'none'},'population_sha256':'a'*64,'mode':'inference'} for i in range(3)]
        estimates={u['unit_id']:{'unit_sha256':digest(u),'evidence_sha256':'b'*64,'accepted_runtime':True,'model_reuse_evidence_sha256':'d'*64,
                   **{s:{'load_seconds':10,'work_seconds':20,'checkpoint_read_seconds':0,'checkpoint_write_seconds':0,'publication_seconds':2} for s in ('central','conservative')}} for u in units}
        retention={'format':'formal-retention-v1','accepted':True,'evidence_sha256':'c'*64,'available_bytes':1000,'peak_required_bytes':900,
                   'preserve_selected_final':True,'preserve_latest_and_previous_resume':True,'preserve_predictions_and_provenance':True}
        packed=pack_allocations(units,estimates,limit_seconds=120,stop_margin_seconds=10,retention=retention)
        self.assertEqual(len(packed['allocations']),1);self.assertEqual(packed['allocations'][0]['central_seconds'],76)
        proj=resource_projection(packed,historical_gpu_seconds=1929,permitted_concurrency=2)
        self.assertEqual(proj['maximum_reservation_gpu_seconds'],120);self.assertEqual(proj['cumulative_project_required_gpu_seconds'],2049)
        self.assertIsNone(proj['completion_time_scenarios'][0]['illustrative_elapsed_hours'])
        units[-1]['execution_identity']['adapter']='different';estimates['2']['unit_sha256']=digest(units[-1])
        self.assertEqual(len(pack_allocations(units,estimates,limit_seconds=120,stop_margin_seconds=10,retention=retention)['allocations']),2)
        retention['available_bytes']=1
        with self.assertRaises(ResourceError):pack_allocations(units,estimates,limit_seconds=120,stop_margin_seconds=10,retention=retention)

if __name__=='__main__':unittest.main()
