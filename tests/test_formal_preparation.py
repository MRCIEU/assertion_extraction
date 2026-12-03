"""Model-free synthetic lifecycle, work-unit and acceptance regressions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from schema_study.execution.resource_contract import ResourceError,digest
from schema_study.legacy.formal_preparation import fixed_development,inference_shards,verify_schedule,bound_resource_workload
from schema_study.preservation.formal_checkpoint import IDENTITY_FIELDS,publish_checkpoint,inspect_checkpoint,resume_spec
from schema_study.legacy.formal_training import accumulation_objective
from schema_study.execution.formal_acceptance import completeness,accepted_unit_receipt,reusable_unit,validate_formal_adapter
from schema_study.models.schedule import learning_rate_at_step
from schema_study.execution.bp1_execution import digest as file_digest
from schema_study.execution.formal_planning import proposed_waves
from schema_study.execution.resource_workload import combine_manifests


def fixture(training=False):
    cond={'dataset':'biored','split':'train' if training else 'test','entity':'E0','predicate':'P0','setting':'sft_train' if training else 'zero_shot'}
    ident={k:'synthetic-'+k for k in ['model','tokenizer','environment','dataset_version','entity_schema','predicate_schema','decoding']}
    ident.update(adapter='none',backend='transformers',repository_commit='a'*40,seed=13,prompt='joint-inferable/2.0.0')
    scope={k:ident[k] for k in ['tokenizer','prompt','entity_schema','predicate_schema']}
    count=32 if training else 7;items=[];measure=[]
    for i in range(count):
        items.append({'item_id':str(i),'candidate_id':str(i%29),'request_id':'r'+str(i%29),'condition':cond,'tail_repeat':i>=29 if training else False})
        measure.append({'item_id':str(i),'input_tokens':100 if i!=2 else 1001,'target_tokens':4 if training else 0,'schema_prefix_tokens':30,
                        'schema_prefix_sha256':'b'*64,'input_sha256':'c'*64,'output_tokens_expected':0 if training else 12,'output_tokens_max':0 if training else 20})
    units=[]
    for start in range(0,count,16 if training else count):
        index=len(units);units.append({'unit_id':'unit'+str(index),'kind':'training' if training else 'inference','identity':ident,'training_steps':1 if training else 0,
                                      'checkpoint_boundary':training,'depends_on':(['unit'+str(index-1)] if index and training else []),'items':items[start:start+16] if training else items})
    task={'version':'resource-task-v1','frozen':True,'identity_scope':scope,'conditions':[cond],'units':units}
    if training:task.update(schedule='stratified_once',original_presentations=29,tail_repeat_presentations=3)
    tokens={'version':'resource-tokens-v1','measured':True,'task_sha256':digest(task),'identity_scope':scope,'items':measure}
    return task,tokens


def state(step=250):
    cfg={'micro_batch_size':1,'effective_batch_size':16,'world_size':1}
    ident={k:'synthetic-'+k for k in IDENTITY_FIELDS};ident.update(policy='A',repository_commit='a'*40,configuration=digest(cfg))
    package={'step':step,'position':step*16,'configuration':cfg,'full_base_weights_saved':False,'adapter':{'q.lora_A':'synthetic-tensor'},
             'optimizer':{'state':{'0':'synthetic-moments'},'param_groups':[{'params':[0],'betas':[.9,.999],'eps':1e-8,'weight_decay':.01,'lr':learning_rate_at_step(step-1,1171,1e-4,.1)}]},'rng':{k:'synthetic-rng' for k in ['python','numpy','torch','cuda']},
             'scheduler':{'name':'linear_decay_after_warmup','step':step,'total_steps':1171,'warmup_ratio':0.1,'base_learning_rate':1e-4},
             'precision_state':{'base':'bfloat16','adapter':'float32','grad_scaler':None,'autocast':False,'quantization':'none'},'fingerprints':{'formal_identity':digest(ident)},'base_revision':ident['base_revision'],'tokenizer_revision':ident['base_revision']}
    return package,ident


def writer(path,package):path.write_text(json.dumps(package))


class CheckpointTests(unittest.TestCase):
    def test_cursor_scheduler_and_duplicate_step(self):
        with tempfile.TemporaryDirectory() as d:
            package,ident=state();path=publish_checkpoint(d,package,ident,writer,previous_step=0,synthetic=True)
            spec=resume_spec(d,ident,end_step=500,allow_synthetic=True)
            self.assertEqual(spec['presentation_start'],4000);self.assertEqual(spec['fit_steps_argument'],500)
            self.assertEqual(spec['next_learning_rate'],learning_rate_at_step(250,1171,1e-4,.1))
            with self.assertRaises(ResourceError):publish_checkpoint(d,package,ident,writer,previous_step=250,synthetic=True)
            with self.assertRaises(ResourceError):resume_spec(d,ident,end_step=250,allow_synthetic=True)
            with self.assertRaises(ResourceError):inspect_checkpoint(path.parent,ident)

    def test_incomplete_and_corrupted_artifact(self):
        for defect in ['rng','optimizer','cursor','scheduler']:
            p,identity=state()
            if defect=='rng':del p['rng']['cuda']
            if defect=='optimizer':p['optimizer']={}
            if defect=='cursor':p['position']-=1
            if defect=='scheduler':p['scheduler']['total_steps']=500
            with tempfile.TemporaryDirectory() as d,self.subTest(defect=defect),self.assertRaises(ResourceError):
                publish_checkpoint(d,p,identity,writer,previous_step=0,synthetic=True)
        with tempfile.TemporaryDirectory() as d:
            p,identity=state();path=publish_checkpoint(d,p,identity,writer,previous_step=0,synthetic=True)
            path.write_text('corrupted')
            with self.assertRaises(ResourceError):inspect_checkpoint(path.parent,identity,allow_synthetic=True)

    def test_interrupted_write_preserves_accepted_progress(self):
        with tempfile.TemporaryDirectory() as d:
            p,identity=state();path=publish_checkpoint(d,p,identity,writer,previous_step=0,synthetic=True)
            next_state,_=state(500)
            def interrupted(path,p):path.write_text('partial');raise OSError('synthetic interrupted write')
            with self.assertRaises(OSError):publish_checkpoint(d,next_state,identity,interrupted,previous_step=250,synthetic=True)
            self.assertEqual(resume_spec(d,identity,end_step=500,allow_synthetic=True)['start_step'],250)
            self.assertTrue(list(Path(d).glob('.pending-*')))
            new=publish_checkpoint(d,next_state,identity,writer,previous_step=250,synthetic=True)
            self.assertTrue(path.exists());self.assertTrue(new.exists())

    def test_exact_identity_and_complete_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p,identity=state();path=publish_checkpoint(d,p,identity,writer,previous_step=0,synthetic=True)
            wrong={**identity,'prompt':'changed'}
            with self.assertRaises(ResourceError):inspect_checkpoint(path.parent,wrong,allow_synthetic=True)
            (path.parent/'COMPLETE').write_text('partial')
            with self.assertRaises(ResourceError):inspect_checkpoint(path.parent,identity,allow_synthetic=True)


class PreparationTests(unittest.TestCase):
    def test_schedule_verified_without_resampling(self):
        task,tokens=fixture(True);original=[{'candidate_id':str(i),'condition':'E0/P0'} for i in range(29)]
        expected={'unique_candidates':29,'presentations':32,'tail_repeats':3,'steps':2,'input_tokens':4101,'target_tokens':128,'total_tokens':4229}
        report,_=verify_schedule(task,tokens,original,expected=expected);self.assertTrue(report['passed'])
        bad=copy.deepcopy(task);bad['units'][0]['items'][0],bad['units'][0]['items'][1]=bad['units'][0]['items'][1],bad['units'][0]['items'][0]
        with self.assertRaises(ResourceError):verify_schedule(bad,{**tokens,'task_sha256':digest(bad)},original,expected=expected)

    def test_shards_keep_oversized_request_and_order(self):
        task,tokens=fixture();shards=inference_shards(task,tokens,max_requests=2,max_input_tokens=500)
        self.assertEqual([r for s in shards for r in s['request_ids']],[str(i) for i in range(7)])
        self.assertEqual(sum(s['oversized_singleton'] for s in shards),1)
        self.assertEqual(shards,inference_shards(task,tokens,max_requests=2,max_input_tokens=500))
        work=bound_resource_workload(task,tokens,shards,task['units'][0]['identity'])
        self.assertEqual(sum(u['requests'] for u in work['units']),7)
        with self.assertRaises(ResourceError):bound_resource_workload(task,tokens,shards[:-1],task['units'][0]['identity'])

    def test_same_development_candidates_and_native_coverage(self):
        candidates=[{'candidate_id':str(i),'dataset':'biored','split':'dev','native_a':'Gene','native_b':'Disease' if i%3 else 'Chemical','gold_fine_relations':['Bind'] if i%2 else []} for i in range(12)]
        result=fixed_development(candidates,3)
        self.assertEqual(result['distinct_candidates'],6);self.assertEqual(result['requests'],144)
        self.assertEqual(result,fixed_development(candidates+[dict(candidates[0],candidate_id='test-only',split='test')],3))
        self.assertTrue(result['same_candidates_all_conditions'])

    def test_loss_objective_is_not_token_weighted(self):
        self.assertEqual(accumulation_objective([2,24],[1,8]),2.5)
        self.assertNotEqual(accumulation_objective([2,24],[1,8]),26/9)
        self.assertAlmostEqual(learning_rate_at_step(116,1171,1e-4,.1),1e-4)
        self.assertEqual(learning_rate_at_step(1170,1171,1e-4,.1),0)

    def test_missing_profiling_keeps_all_work_visible(self):
        task,tokens=fixture();work=combine_manifests(task,tokens)
        waves=proposed_waves(work['units'],[],max_walltime_seconds=3600)
        self.assertEqual(len(waves),len(work['units']));self.assertEqual(waves[0]['state'],'awaiting_profile')
        self.assertEqual(waves[0]['requests'],7);self.assertFalse(waves[0]['execution_authorised'])

    def test_unapproved_environment_change_rejected(self):
        task,tokens=fixture();shards=inference_shards(task,tokens)
        ident={**task['units'][0]['identity'],'environment':'unapproved-new-environment'}
        with self.assertRaises(ResourceError):bound_resource_workload(task,tokens,shards,ident)


class AcceptanceTests(unittest.TestCase):
    def test_failures_never_become_negatives_and_missing_is_explicit(self):
        refs=[{'request_id':str(i)} for i in range(6)];execution={str(i):{'synthetic':True} for i in range(6)}
        outputs=[('valid_negative','{"entity_a_type":"Entity","entity_b_type":"Entity","relations":[]}',True,'completed','eos'),
                 ('invalid_label_or_shape','{"entity_a_type":"UNKNOWN","entity_b_type":"Entity","relations":[]}',True,'completed','eos'),
                 ('parse_failure','not-json',True,'completed','eos'),('incomplete_output','{}',False,'completed','length'),('runtime_failure',None,False,'failed',None)]
        rows=[]
        from schema_study.design.joint_contract import parse_output
        for i,(status,raw,complete,process,finish) in enumerate(outputs):
            parsed=parse_output(raw,['Entity'],['RELATED_TO'],execution_status=process,complete=complete)
            rows.append({'request_id':str(i),'raw_output':raw,'output_complete':complete,'execution_status':process,'finish_reason':finish,'execution':execution[str(i)],**parsed})
        report,accepted=completeness(refs,rows,entity_labels=['Entity'],predicate_labels=['RELATED_TO'],expected_execution=execution)
        self.assertFalse(report['execution_complete']);self.assertEqual(report['statuses']['valid_negative'],1)
        self.assertEqual(report['statuses']['missing_prediction'],1)
        self.assertTrue(all(r['prediction'] is None for r in accepted[1:]))
        rows[1]['status']='valid_negative'
        with self.assertRaises(ResourceError):completeness(refs,rows,entity_labels=['Entity'],predicate_labels=['RELATED_TO'],expected_execution=execution)

    def test_receipt_reuse_requires_exact_files_and_execution(self):
        with tempfile.TemporaryDirectory() as d:
            records=[{'request_id':'r','status':'runtime_failure','synthetic':True}]
            p=Path(d)/'ledger';p.write_text(json.dumps(records[0])+'\n')
            unit={'planned_unit_id':'synthetic-unit','request_ids':['r'],'requests':1,'token_sequence_identity':'synthetic'}
            binding={'adapter':'none'};report={'execution_complete':True,'expected':1,'statuses':{'runtime_failure':1},'stored_rows_sha256':digest(records)}
            receipt=accepted_unit_receipt(unit,p,report,binding)
            self.assertTrue(reusable_unit(receipt,unit,binding))
            with self.assertRaises(ResourceError):reusable_unit(receipt,unit,{'adapter':'different'})
            p.write_text('changed')
            with self.assertRaises(ResourceError):reusable_unit(receipt,unit,binding)

    def test_smoke_and_untrained_adapters_rejected_before_file_reads(self):
        for manifest in [{},{'version':'formal-adapter-v1','role':'smoke'},{'version':'formal-adapter-v1','role':'formal_final','accepted':True,'synthetic':True}]:
            with self.assertRaises(ResourceError):validate_formal_adapter(manifest,{},'/nonexistent-synthetic')

    def test_complete_adapter_contract_binds_actual_files_and_final_receipts(self):
        # Emulated production-shaped metadata over plainly marked synthetic bytes.
        with tempfile.TemporaryDirectory(prefix='synthetic-adapter-') as d:
            root=Path(d);package,ident=state(1171)
            checkpoint=publish_checkpoint(root/'checkpoints',package,ident,writer,previous_step=0,synthetic=False).parent/'manifest.json'
            acceptance=root/'synthetic-acceptance.json';acceptance.write_text(json.dumps({'accepted':True,'completed_steps':1171,'identity_sha256':digest(ident)}))
            adapter=root/'adapter';adapter.mkdir()
            (adapter/'adapter_model.safetensors').write_bytes(b'SYNTHETIC BYTES: NOT A MODEL')
            config={'peft_type':'LORA','r':16,'lora_alpha':32,'lora_dropout':.05,'base_model_name_or_path':'synthetic-base'}
            (adapter/'adapter_config.json').write_text(json.dumps(config))
            files={p.name:file_digest(p) for p in adapter.iterdir()}
            manifest={'version':'formal-adapter-v1','role':'formal_final','accepted':True,'synthetic':False,'completed_steps':1171,'presentations':18736,'policy':'A','checkpoint_step':1171,
                      'identity':ident,'files':files,'base_model_name_or_path':'synthetic-base','load_strategy':'peft_unmerged_single_gpu','checkpoint_receipt_sha256':file_digest(checkpoint),
                      'training_acceptance_sha256':file_digest(acceptance),'checkpoint_receipt':{'path':str(checkpoint),'sha256':file_digest(checkpoint)},'training_acceptance':{'path':str(acceptance),'sha256':file_digest(acceptance)}}
            self.assertEqual(validate_formal_adapter(manifest,ident,adapter),digest(manifest))
            with self.assertRaises(ResourceError):validate_formal_adapter(manifest,{**ident,'base_revision':'other-base'},adapter)
            (adapter/'adapter_model.safetensors').write_bytes(b'CORRUPTED SYNTHETIC BYTES')
            with self.assertRaises(ResourceError):validate_formal_adapter(manifest,ident,adapter)


if __name__=='__main__':unittest.main()
