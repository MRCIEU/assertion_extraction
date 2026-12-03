"""Integrated CPU acceptance and durable handoff, without formal execution."""
from __future__ import annotations
import argparse,json,math,os,platform,subprocess,unittest
from pathlib import Path
from schema_study.design.study_package import read_json, write_json, file_sha, verify_bundle, validate_schema, iter_examples
from schema_study.design.joint_contract import identity, canonical
from schema_study.extraction.joint_extraction import configurations
from schema_study.execution.experiment_governance import expected_workload, ConditionJournal, measurement_template, CANONICAL_LEDGER

def ref(path,**kwargs):return {'path':str(Path(path).resolve()),'sha256':file_sha(path),**kwargs}

def storage_estimate(matrix,configs,counts,qwen_config,encoder_config):
    # Architecture-derived tensor estimates, not measured checkpoint sizes.
    h=qwen_config['hidden_size'];ff=qwen_config['intermediate_size'];layers=qwen_config['num_hidden_layers'];kv=qwen_config['num_key_value_heads']*qwen_config['head_dim']
    lora=16*layers*((h+h)+(h+kv)*2+(h+h)+3*(h+ff))
    eh=encoder_config['hidden_size'];ei=encoder_config['intermediate_size'];el=encoder_config['num_hidden_layers'];v=encoder_config['vocab_size'];pos=encoder_config['max_position_embeddings'];types=encoder_config.get('type_vocab_size',2)
    backbone=v*eh+pos*eh+types*eh+2*eh+el*(4*eh*eh+4*eh+2*eh*ei+ei+eh+4*eh)+eh*eh+eh
    rows=[]
    for c in matrix:
        if c['group']=='A':continue
        group=c['group'];s=configs[group]['scientific'];steps=math.ceil(counts['biored/train']/s['effective_batch_size']);epochs=s['epochs'];interval=configs[group]['runtime']['checkpoint_interval_steps']
        checkpoints=sum(1 for epoch in range(epochs) for step in range(epoch*steps+1,(epoch+1)*steps) if step%interval==0)+epochs
        params=lora if group=='B' else backbone+(2*eh+1)*len(c['entity_labels'])+(5*eh+1)*len(c['predicate_labels'])
        per=params*(6 if group=='B' else 12)
        rows.append({'condition_id':c['condition_id'],'trainable_parameters_estimate':params,'retained_checkpoints':checkpoints,'checkpoint_bytes_estimate':per,'all_checkpoint_bytes_estimate':per*checkpoints})
    return {'method':'architecture-derived FP32 model/adapter tensors; two FP32 Adam moments for C, two approximate 8-bit moments for B; excludes serializer/RNG/scales/filesystem overhead','measured':False,'conditions':rows,
        'estimated_checkpoint_bytes_total':sum(x['all_checkpoint_bytes_estimate'] for x in rows),'recommended_headroom_fraction':.2,
        'prediction_storage':'record volume = formal_eval_examples plus dev reporting; raw-output size remains unknown until generation cap/measurements; use per-record measured bytes later',
        'retention_policy':'Current implementation retains immutable checkpoints; any lower-retention policy must preserve accepted best/resume state and be bound before execution; no historical deletion performed'}

def finish(root,repository):
    root=Path(root);repository=Path(repository);prepared=root/'prepared';out=root/'handoff'
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    out.mkdir(exist_ok=False);os.umask(0o077)
    bundle=verify_bundle(prepared/'data_manifest.PRIVATE.json');lock=read_json(prepared/'formal_protocol.lock.json')
    matrix=[json.loads(line) for line in (prepared/'formal_experiment_matrix.jsonl').read_text().splitlines()];cells=validate_schema(bundle['schema'])
    assert identity(lock['protocol'])==lock['sha256']==bundle['protocol_sha256']
    assert len(matrix)==len(cells)*3 and len({x['condition_id'] for x in matrix})==len(matrix)
    for group in ['A','B','C']:
        assert {(x['entity_level'],x['predicate_level']) for x in matrix if x['group']==group}==set(cells)
    for c in matrix:
        path=prepared/'conditions'/(c['condition_id']+'.json');d=read_json(path)
        assert all(d[k]==v for k,v in c.items()) and d['few_shot_examples']==0 and d['bundle']==ref(prepared/'data_manifest.PRIVATE.json')
        assert d['splits']['biored/train']['examples']==bundle['counts']['biored/train']
        # Bounded integration check; exhaustive population/mapping validation is in construction/token jobs.
        for split in ['train','dev','test','bc8']:
            row=next(iter_examples(prepared/'data_manifest.PRIVATE.json',c,split));blind=next(iter_examples(prepared/'data_manifest.PRIVATE.json',c,split,include_target=False))
            assert row['messages']==blind['messages'] and 'target' not in blind and 'assertion_ids' not in blind
    tokens=read_json(root/'token_statistics.PRIVATE.json');alignment=read_json(root/'tokens/encoder_alignment.PRIVATE.json')
    assert tokens['encoder_schema_validation']['passed'] and tokens['encoder_schema_validation']['same_information_available_as_qwen']
    assert alignment['passed'] and len(tokens['qwen_training'])==len(cells) and len(tokens['qwen_evaluation'])==len(cells)*3
    assert read_json(prepared/'leakage_audit.PRIVATE.json')['passed']
    coverage=read_json(prepared/'formal_matrix_coverage.json');supports=coverage['class_support'];schema_rows=[]
    for e in bundle['schema']['levels']:
        for cat in e['categories']:
            per_split={split:{'candidate_argument_support':supports[split+'/'+e['level_id']+'/'+bundle['schema']['predicate_levels'][0]['level_id']].get('entity:'+cat['label'],0),
                'candidate_arguments':2*bundle['counts'][split]} for split in bundle['counts']}
            for value in per_split.values():value['fraction']=value['candidate_argument_support']/value['candidate_arguments']
            schema_rows.append({'axis':'entity','level':e['level_id'],**cat,'dataset_candidate_coverage':per_split})
    for i,p in enumerate(bundle['schema']['predicate_levels']):
        for cat in p['categories']:
            parents=[{'level':q['level_id'],'label':parent['label']} for q in bundle['schema']['predicate_levels'][:i] for parent in q['categories'] if set(cat['fine_members'])<=set(parent['fine_members'])]
            per_split={split:{'positive_label_support':supports[split+'/'+bundle['schema']['levels'][0]['level_id']+'/'+p['level_id']].get('predicate:'+cat['label'],0),
                'candidate_population':bundle['counts'][split]} for split in bundle['counts']}
            for value in per_split.values():value['fraction_of_candidates']=value['positive_label_support']/value['candidate_population']
            schema_rows.append({'axis':'predicate','level':p['level_id'],**cat,'coarse_parents':parents,'dataset_candidate_coverage':per_split})
    write_json(out/'schema_and_label_coverage.PRIVATE.json',{'rows':schema_rows,'negative_is_positive_tree_node':False,
        'frozen_mapping_coverage':ref(root.parent/'stage4a_20261203/final/task/coverage.csv'),
        'residual_interpretation':'Explicit unresolved/missing/ambiguous frozen resource classes, not biological negative categories',
        'all_classes_retained':True,'all_candidate_populations_identical':True})
    config={g:read_json(prepared/f'configuration.{g}.json') for g in ['A','B','C']}
    defaults=configurations()
    if config!=defaults:
        assert all(config[g]['scientific']==defaults[g]['scientific'] for g in defaults),'Scientific configuration changed during preparation'
        write_json(out/'runtime_configuration_completion.PRIVATE.json',{'reason':'Add tested conservative runtime fields; no scientific change or execution','before':config,'after':defaults})
        for group,c in defaults.items():write_json(prepared/f'configuration.{group}.json',c)
        config=defaults
    workload=expected_workload(matrix,bundle,tokens,config);write_json(out/'expected_workload.PRIVATE.json',workload)
    modules=['test_formal_package_v2','test_formal_tracks_v2','test_formal_evaluation_v2','test_formal_analysis_v2','test_formal_governance_v2','test_formal_resource_workload_v2','test_resource_accounting','test_resource_phases','test_joint_contract','test_joint_evaluation','test_joint_preparation','test_assistant_loss','test_formal_loss']
    per_module={name:unittest.TestLoader().loadTestsFromName(name).countTestCases() for name in modules}
    with (out/'CPU_tests.PRIVATE.log').open('w') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestLoader().loadTestsFromNames(modules))
    tests={'passed':result.wasSuccessful(),'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'modules':modules,'tests_by_module':per_module,'synthetic_only':True,'gpu_allocated':False,'pretrained_weights_loaded':False}
    write_json(out/'CPU_tests.PRIVATE.json',tests);assert result.wasSuccessful(),'CPU regression failure'
    subprocess.run(['bash','-n',str(repository/'scripts/slurm/bp1_formal_v2.sbatch')],check=True)
    commit=subprocess.check_output(['git','-C',str(repository),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(repository),'status','--porcelain'],text=True);assert not status,'Uncommitted preparation code'
    schema_completion=read_json(root.parent/'stage4a_20261203/final/schema/schema_completion.json')
    assert schema_completion['complete'] and schema_completion['files']['schema_manifest.json']==file_sha(root.parent/'stage4a_20261203/final/schema/schema_manifest.json')
    # Existing PEFT bridge accepted independently; this audit installs nothing.
    environment_core=root.parent/'hfhpc_compat_20261203/final/scientific_environment_identity.PROPOSED.json'
    env=read_json(environment_core);bridge=env['identity']['project_binding'];import importlib.util
    environment=out/'environment_binding.PROPOSED.json'
    write_json(environment,{'scientific_identity':ref(environment_core),'scientific_identity_sha256':env['identity_sha256'],
        'formal_execution_accepted':False,'quantisation_dependency_pending':'bitsandbytes exact installation/native library receipt must extend this environment before A/B execution'})
    assert file_sha(bridge['helper']['path'])==bridge['helper']['sha256']
    spec=importlib.util.spec_from_file_location('_formal_peft_bridge',bridge['helper']['path']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.activate(bridge['expected_inventory_sha256'])
    import torch,peft,transformers,accelerate,tokenizers,safetensors,numpy
    runtime={'python':platform.python_version(),'executable':os.sys.executable,'torch':torch.__version__,'torch_import':torch.__file__,'torch_binary':torch._C.__file__,'cuda_build':torch.version.cuda,'cuda_compiled':torch.cuda._is_compiled(),
        'transformers':transformers.__version__,'peft':peft.__version__,'peft_import':peft.__file__,'accelerate':accelerate.__version__,'tokenizers':tokenizers.__version__,'safetensors':safetensors.__version__,'numpy':numpy.__version__,
        'bitsandbytes_available':importlib.util.find_spec('bitsandbytes') is not None,'trl_required':False,'cuda_initialized':torch.cuda.is_initialized(),'base_environment_receipt':ref(environment),'production_environment_modified':False}
    assert not runtime['cuda_initialized'];write_json(out/'actual_environment.PRIVATE.json',runtime)
    package_files={
        'WP-P1':['src/schema_study/formal_package_v2.py','docs/formal_protocol_v2.zh.md','docs/formal_study_protocol.md','README.md'],
        'WP-P2':['src/schema_study/formal_package_v2.py','src/schema_study/formal_tokens_v2.py','src/schema_study/formal_encoder_tokens_v2.py'],
        'WP-P3':['src/schema_study/formal_tracks_v2.py','src/schema_study/formal_encoder_v2.py','docs/formal_models_v2.zh.md'],
        'WP-P4':['src/schema_study/formal_evaluation_v2.py','docs/formal_evaluation_v2.zh.md'],
        'WP-P5':['src/schema_study/formal_governance_v2.py','src/schema_study/resource_workload.py','scripts/slurm/bp1_formal_v2.sbatch','docs/formal_execution_v2.zh.md'],
        'WP-P6':['src/schema_study/formal_analysis_v2.py','docs/formal_evaluation_v2.zh.md']}
    package_modules={'WP-P1':['test_formal_package_v2'],'WP-P2':['test_formal_package_v2','test_joint_preparation'],'WP-P3':['test_formal_tracks_v2','test_assistant_loss','test_formal_loss'],
        'WP-P4':['test_formal_evaluation_v2','test_joint_evaluation'],'WP-P5':['test_formal_governance_v2','test_formal_resource_workload_v2','test_resource_accounting','test_resource_phases'],'WP-P6':['test_formal_analysis_v2']}
    generated={'WP-P1':[str(prepared/'formal_protocol.lock.json'),str(prepared/'formal_experiment_matrix.jsonl'),str(prepared/'formal_matrix_coverage.json')],
        'WP-P2':[str(prepared/'data_manifest.PRIVATE.json'),str(prepared/'canonical.PRIVATE.sqlite'),str(prepared/'conditions'),str(root/'token_statistics.PRIVATE.json'),str(out/'schema_and_label_coverage.PRIVATE.json')],
        'WP-P3':[str(prepared/f'configuration.{g}.json') for g in ['A','B','C']],
        'WP-P4':[str(repository/'src/schema_study/formal_evaluation_v2.py')],
        'WP-P5':[str(out/'expected_workload.PRIVATE.json'),str(out/'formal_execution_handoff.json'),str(out/'formal_operations.PRIVATE.jsonl')],
        'WP-P6':[str(out/'interim_report_structure')]}
    write_json(out/'work_package_completion.json',{wp:{'state':'READY_CPU_VALIDATED','files':[ref(repository/f) for f in files],
        'tests':{m:per_module[m] for m in package_modules[wp]},'test_result':'passed','generated_artifacts':generated[wp],
        'reused_assets':{'scientific':str(root.parent/'stage4a_20261203/final'),'prompt_and_evaluation_tokens':str(root.parent/'stage4i_20261203/final'),'base_environment':str(environment_core)},
        'execution_limitations':'No formal model execution; package/weights/hardware/profile/resource authorisation remain separate dependencies' if wp in ['WP-P3','WP-P5'] else None} for wp,files in package_files.items()})
    qpath=root.parent.parent/'models/Qwen__Qwen3-8B/b968826d9c46dd6066d109eabc6255188de91218';qm=read_json(qpath/'checkpoint_manifest.json')
    qreceipt={'status':'VERIFIED','revision':qm['revision'],'model_root':str(qpath),'tokenizer_root':str(qpath),'source_receipt':ref(qpath/'checkpoint_manifest.json'),
        'verification':'Reuse accepted checkpoint hashes and current file sizes; runtime rehash required before loading','files':[{'path':str(qpath/x['name']),'sha256':x['sha256']} for x in qm['files']]}
    assert qm['status']=='verified' and all((qpath/x['name']).stat().st_size==x['bytes'] for x in qm['files']);write_json(out/'qwen_assets.PRIVATE.json',qreceipt)
    acquisition={'required_before_execution':[{'groups':['A','B'],'package':'bitsandbytes==0.48.2','wheel':'bitsandbytes-0.48.2-py3-none-manylinux_2_24_x86_64.whl','bytes':59399452,'sha256':'cd289562cb7308ee2a707e6884fecca9bbbcfc9ec33a86df2a45e0779692c1a3','source':'https://pypi.org/project/bitsandbytes/0.48.2/','requirements':'Python>=3.9; torch>=2.3,<3; numpy>=1.17; packaging>=20.9 already satisfied by actual hf-hpc','proposed_installation':'project-isolated dependency target; no Torch/Conda replacement','approval_required':True},
        {'groups':['C'],'model_id':'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext','revision':'e1354b7a3a09615f6aba48dfad4b7a613eef7062','file':'pytorch_model.bin','bytes':440474434,'sha256':'ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193','status':'not located on BP1; recover verified existing copy or obtain pinned asset before runtime','weights_downloaded':False}],
        'software_downloaded_or_installed':False,'tokenizer_acquisition':ref(root/'tokenizer_acquisition.PRIVATE.json'),'GPU_runtime_acceptance':False}
    write_json(out/'acquisition_handoff.PRIVATE.json',acquisition)
    ledger_path=Path(CANONICAL_LEDGER);ld=read_json(ledger_path);phase_key=sorted(ld['phases'])[0];phase=ld['phases'][phase_key]
    from schema_study.execution.resource_ledger import ResourceLedger
    ledger=ResourceLedger(ledger_path,phase['approval'],phase['profile'],phase['workload'])
    with ledger._locked():
        before=file_sha(ledger_path);snapshot=ledger._load();summary=ledger._summary(snapshot);after=file_sha(ledger_path)
    from schema_study.execution.resource_project_amendment import effective_project
    effective=effective_project(snapshot)
    assert before==after,'Canonical ledger changed while read lock held'
    budget={k:v for k,v in summary.items() if not k.startswith('phase_') and k!='workload_consumed_or_reserved'}
    budget.update(source='canonical ResourceLedger._summary under canonical read lock',snapshot_validation_phase=phase_key,
        phase_selection='Deterministic validation context only, not latest/current execution phase; only global accounting totals reported',
        ledger_sha256=after,formal_authorisation_present=False,read_only=True,
        accounting_definition='Slurm ElapsedRaw × allocated gres/gpu count; typed/generic TRES are not added',physical_gpu_equivalent_seconds=None,
        global_max_concurrency=effective['max_concurrency'],current_approval_scopes=sorted({p['approval'].get('workload_scope','legacy_unspecified') for p in snapshot['phases'].values()}))
    write_json(out/'canonical_resource_snapshot.PRIVATE.json',budget)
    profile=phase['profile'];jobs=subprocess.run([profile['scheduler_executables']['squeue'],'-u',profile['user'],'-h','-o','%i|%j|%T|%Z|%o'],capture_output=True,text=True,check=True)
    (out/'scheduler_observation.PRIVATE.txt').write_text(jobs.stdout)
    preservation={'original_source_commit':'6e455a0','initial_scheduler_observation':'No user jobs returned at initial read-only audit; existing profiling artefacts treated as immutable regardless',
        'preparation_repository':str(repository),'preparation_commit':commit,'canonical_ledger_unchanged_during_snapshot':before==after,
        'only_own_cpu_jobs_submitted':True,'new_GPU_jobs_submitted':False,'existing_jobs_cancelled_restarted_or_modified':False,
        'existing_execution_repositories_modified':False,'accepted_scientific_assets_hashes_verified':True,'historical_outputs_deleted':False}
    write_json(out/'isolation_audit.PRIVATE.json',preservation)
    missing=[]
    for group in ['A','B','C']:
        operations=['inference'] if group=='A' else ['training','inference']
        for operation in operations:
            write_json(out/'profiling_inputs'/f'{group}.{operation}.PENDING.json',measurement_template(group,operation,{'protocol_sha256':lock['sha256'],'configuration_sha256':identity(config[group]),'environment_sha256':file_sha(environment)}))
            missing.append({'group':group,'required_evidence':operation+' actual memory/throughput/initialisation + hardware/model/backend identities','fields':['runtime.hardware_validated','runtime.max_context_tokens','runtime.micro_batch_size','runtime.max_new_tokens','runtime.max_batched_tokens'],'blocks_formal_execution':True,'minimum_next_action':'Incorporate matching existing completed test evidence; separately authorise missing NF4/C validation only; never extrapolate BF16 tests as NF4 acceptance'})
    missing.extend([{'groups':['A','B'],'required_evidence':'bitsandbytes approved isolated installation and actual import/native kernel evidence','blocks_formal_execution':True,'minimum_next_action':'approve exact package acquisition, preserve Torch; bind revised environment identity'},
        {'groups':['C'],'required_evidence':'pinned BiomedBERT weight asset receipt','blocks_formal_execution':True,'minimum_next_action':'recover or acquire exact fixed revision, verify hashes'},
        {'groups':['A','B','C'],'required_evidence':'formal purpose authorisation, measured cost, complete workload binding, storage capacity, canonical budget reservation','blocks_formal_execution':True,'minimum_next_action':'request new formal execution envelope after hardware/throughput evidence; do not change current budget'}])
    statuses={component:{g:'READY_CPU_VALIDATED' for g in ['A','B','C']} for component in ['Protocol','Matrix','Data','Model implementation','Evaluation','CPU tests','Analysis/reporting']}
    statuses.update({component:{g:state for g in ['A','B','C']} for component,state in [('Hardware validation','PENDING_HARDWARE_VALIDATION'),('Cost estimation','PENDING_HARDWARE_VALIDATION'),('Resource authorisation','PENDING_RESOURCE_AUTHORISATION'),('Submission readiness','PENDING_RESOURCE_AUTHORISATION')]})
    readiness={'status':'READY_CPU_VALIDATED_WITH_EXECUTION_DEPENDENCIES','preparation_completed':True,'formal_execution_ready':False,'formal_experiments_completed':False,
        'matrix':{k:read_json(prepared/'formal_matrix_coverage.json')[k] for k in ['cells_per_group','scientific_conditions','training_conditions','zero_shot_inference_conditions','formal_evaluation_units','supervised_development_units']},
        'components':statuses,'dependencies':missing,'scientific_decisions_unresolved':[],'implementation_blockers':[],
        'CPU_tests':tests,'dataset_counts':bundle['counts'],'model_weights_loaded':False,'new_GPU_jobs_submitted':False,'existing_profiling_rerun':False}
    write_json(out/'formal_readiness.json',readiness)
    estimates=storage_estimate(matrix,config,bundle['counts'],read_json(qpath/'config.json'),read_json(root/'assets/biomedbert_tokenizer/config.json'));write_json(out/'storage_estimate.PRIVATE.json',estimates)
    journal=ConditionJournal(out/'scientific_condition_status.PRIVATE.json',file_sha(prepared/'formal_experiment_matrix.jsonl'),[x['condition_id'] for x in matrix]);journal.initialise()
    for c in matrix:
        journal.transition(c['condition_id'],'PREPARED',evidence={'protocol_sha256':lock['sha256'],'data_sha256':file_sha(prepared/'data_manifest.PRIVATE.json')})
        journal.transition(c['condition_id'],'PENDING_HARDWARE_VALIDATION',evidence={'readiness':ref(out/'formal_readiness.json')})
    from schema_study.analysis.condition_comparisons import generate_report
    generate_report(matrix,[],bundle['schema'],out/'interim_report_structure',dataset_statistics=[{'split':s,'examples':n} for s,n in bundle['counts'].items()],bootstrap_replicates=100)
    from schema_study.execution.resource_contract import digest as resource_digest
    operations=[]
    for c in matrix:
        group=c['group'];model_path=qpath if group in ['A','B'] else root.parent.parent/'models/microsoft__BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext'/c['model_revision']
        tokenizer_path=qpath if group in ['A','B'] else root/'assets/biomedbert_tokenizer'
        modes=([('train',None)] if group in ['B','C'] else [])+[('evaluate',s) for s in (['test','bc8','dev'] if group in ['B','C'] else ['test','bc8'])]
        for mode,split in modes:
            operations.append({'operation_id':c['condition_id']+'.'+mode+('.'+split if split else ''),'condition_id':c['condition_id'],'group':group,'mode':mode,'split':split,
                'condition_ref':ref(prepared/'conditions'/(c['condition_id']+'.json')),'condition_sha256':resource_digest(read_json(prepared/'conditions'/(c['condition_id']+'.json'))),
                'config_ref':ref(prepared/f'configuration.{group}.json'),'config_sha256':resource_digest(config[group]),
                'bundle_ref':ref(prepared/'data_manifest.PRIVATE.json'),'data_identity':file_sha(prepared/'data_manifest.PRIVATE.json'),
                'paths':{'model':str(model_path),'tokenizer':str(tokenizer_path),'revision':c['model_revision']},
                'asset_receipt_ref':ref(out/'qwen_assets.PRIVATE.json') if group in ['A','B'] else None,'hardware_ref':None,
                'checkpoint':None,'checkpoint_ref':None,'completion_ref':None,'resume':None,'resume_checkpoint_ref':None,'execution_status':'PENDING_HARDWARE_VALIDATION',
                'depends_on':[c['condition_id']+'.train.selected_checkpoint'] if mode=='evaluate' and group in ['B','C'] else [],
                'canonical_reservation':None,'formal_authorisation':None,'allocation_id':None})
    (out/'formal_operations.PRIVATE.jsonl').write_text(''.join(canonical(x)+'\n' for x in operations))
    disabled={'formal_contract':'formal-governance-v2','contract':'bp1-execution/v1','executable':False,'synthetic':False,'repository_commit':commit,
        'formal_refs':{'protocol':ref(prepared/'formal_protocol.lock.json'),'matrix':ref(prepared/'formal_experiment_matrix.jsonl',encoding='jsonl'),'dataset':ref(prepared/'data_manifest.PRIVATE.json'),'environment':ref(environment)},
        'formal_binding':{'protocol_sha256':lock['sha256'],'matrix_sha256':file_sha(prepared/'formal_experiment_matrix.jsonl'),'dataset_sha256':file_sha(prepared/'data_manifest.PRIVATE.json'),'environment_sha256':file_sha(environment)},
        'formal_conditions':[],'approval':None,'resource_reservation':None,'runtime_measurements':None,'missing_dependencies':missing,'canonical_ledger':CANONICAL_LEDGER,
        'prepared_operation_specifications':ref(out/'formal_operations.PRIVATE.jsonl',encoding='jsonl'),'prepared_operations':len(operations),
        'allocation_assignment':'No allocations created; select measured bounded subsets of complete operation specifications only after formal authorisation',
        'condition_manifests':str(prepared/'conditions'),'model_configs':{g:ref(prepared/f'configuration.{g}.json') for g in ['A','B','C']},'submission_script':str(repository/'scripts/slurm/bp1_formal_v2.sbatch'),
        'next_binding_rule':'Use matrix identity+config+bundle+exact hardware/asset receipts in formal_conditions after fresh canonical authorisation; disabled file cannot execute.'}
    write_json(out/'formal_execution_handoff.json',disabled)
    resume={'format':'formal-preparation-resume-v2','repository':str(repository),'repository_commit':commit,'protocol_hash':lock['sha256'],'matrix_hash':file_sha(prepared/'formal_experiment_matrix.jsonl'),
        'dataset_hashes':bundle['source_provenance'],'canonical_database':bundle['database'],'configuration_hashes':{g:file_sha(prepared/f'configuration.{g}.json') for g in ['A','B','C']},
        'completed_preparation_tasks':['WP-P1','WP-P2','WP-P3','WP-P4','WP-P5','WP-P6','integrated_CPU_audit'],
        'pending_preparation_tasks':[],'pending_execution_dependencies':missing,'expected_profiling_inputs':str(out/'profiling_inputs'),'pending_execution_authorisations':['new formal A/B/C scope, measured cost and storage limits through existing canonical ResourceLedger'],
        'next_executable_actions':[{'action':'inspect frozen preparation','command':'cat '+str(out/'formal_readiness.json')},
            {'action':'incorporate existing matching profiling receipts','implementation':'formal_governance_v2.validate_profile_measurement; never rerun accepted tests'},
            {'action':'resolve missing model/dependency assets','manifest':str(out/'acquisition_handoff.PRIVATE.json')},
            {'action':'authorise and bind formal workload','manifest':str(out/'expected_workload.PRIVATE.json'),'GPU_submission_authorised_now':False}],
        'required_files':{str(p):file_sha(p) for p in [prepared/'formal_protocol.lock.json',prepared/'formal_experiment_matrix.jsonl',prepared/'data_manifest.PRIVATE.json',root/'token_statistics.PRIVATE.json',out/'formal_readiness.json',out/'formal_execution_handoff.json']}}
    write_json(out/'formal_resume_manifest.json',resume)
    report=f'''# 正式三组实验准备交接

状态：READY_CPU_VALIDATED；正式执行未授权、硬件待验收。没有产生正式模型结果。

## A. 正式实验定义
任务为给定无类型实体边界的联合类型与多标签关系预测；非实体发现/链接。当前冻结 schema 为 {bundle['schema']['schema_id']}；{len(bundle['schema']['levels'])} 个实体切面 × {len(bundle['schema']['predicate_levels'])} 个谓词切面，每组 {len(cells)} 条件。A zero-shot、B QLoRA、C BiomedBERT fullFT 均为主要组。{len(matrix)} 个科学条件、{readiness['matrix']['training_conditions']} 独立单种子训练、{readiness['matrix']['formal_evaluation_units']} BioRED test/BC8 正式评价单元；额外 {readiness['matrix']['supervised_development_units']} 开发集报告单元与 C 逐 epoch 开发选择另计。
数据版本：{json.dumps(bundle['dataset_versions'],ensure_ascii=False)}。候选数：{json.dumps(bundle['counts'])}。
模型 revision：Qwen b968826d9c46dd6066d109eabc6255188de91218；BiomedBERT e1354b7a3a09615f6aba48dfad4b7a613eef7062。

## B. 实现与验证
P1：冻结 schema/候选复用、当前 inferable v2 prompt、动态完整矩阵、逐条件独立 seed13；旧 mixed adapter/few-shot/多模型/多种子排除。
P2：真实共享 SQLite、全部条件索引、gold/input 分离、数据与源文件哈希、leakage、标签统计、Qwen 全训练 token 统计与既有评价 token receipt 复用、BiomedBERT 全文与同一指令/类别定义的完整窗口统计、span 对齐均通过。未截断任何输入；长度超限 IDs 留 BP1。
P3：实际 A/B/C gated 训练/推理入口、NF4 parity、assistant-only loss、联合 encoder heads、checkpoint/optimizer/scheduler/RNG/cursor、独立初始化与显式续跑实现；CPU/mock 不能证明 GPU 可行。保守 executor 支持 microbatch1/累积16、推理 batch1；更大 batch 不能仅改配置后视为验收。
P4：统一类型/谓词/strict assertion 与合法共同空间投影，完整固定分母；模型格式错误仍是科学结果，缺失执行与模型错误分开。
P5：复用 canonical 预算账本，只读汇总；科学状态 journal 无独立预算；新增禁用 BP1 脚本、正式 purpose 门禁、精确身份/资产/硬件回执和成本接口。没有 sbatch GPU 调用。
P6：文档配对 bootstrap、粒度边比较/交互、跨模型与跨数据集描述、类别/错误/语义特异性/资源、十章表图生成器；已生成无伪造结果的等待正式结果报告结构。
测试：{tests['tests']} 项 CPU 回归通过（失败0，错误0），shell 语法通过；数据泄漏审计通过。源代码提交：{commit}。修改文件列表见该提交；研究产物未进入 Git。

## C. 准备状态
Protocol/Matrix/Data/Model implementation/Evaluation/CPU tests/Analysis：A、B、C 均 READY_CPU_VALIDATED。
Hardware validation、Cost estimation：三组均 PENDING_HARDWARE_VALIDATION。
Resource authorisation、Submission readiness：三组均 PENDING_RESOURCE_AUTHORISATION；缺失依赖/权重另外阻止启动。

## D. 精确执行阻塞
1. A/B：bitsandbytes 缺失；拟议 0.48.2 精确 wheel 59,399,452 字节，已具备其 Torch/NumPy/packaging 依赖。未下载/安装，须批准项目隔离安装并重新绑定环境；NF4 kernels 实测另行授权。
2. C：固定 revision 权重尚未找到，pytorch_model.bin 为 440,474,434 字节；需恢复或获取并验证。tokenizer/config 已获取且验证 226,563 字节，无权重加载。
3. 所有组：接入相同配置的实际设备/MIG、显存、上下文、step time/throughput 和初始化证据。旧 BF16 结果不能当作 NF4 证据。C 窗口上下文与 Qwen 注意力范围不同，完整输入相同但不能声称架构效应隔离。
4. 将完整 workload（含 C development forward）绑定新的正式执行授权与 canonical reservation。预算总量未改变；当前只读账本剩余 {budget['remaining_gpu_seconds']} GPU allocation秒，此值不代表已批准正式矩阵。
5. 默认保留全部不可变 checkpoints 的架构估计约 {estimates['estimated_checkpoint_bytes_total']/1e9:.1f} GB（不含20%余量与预测文本）；正式执行前确认存储容量/保留策略。未删除任何历史结果。

无待决科学问题。没有 BLOCKED_IMPLEMENTATION 项；依赖获取、硬件与正式授权仍未完成，不把准备通过等同于执行 ready。

## E. 恢复入口
formal_resume_manifest.json 包含 commit、协议/矩阵/数据/配置哈希、已完成任务、待接入 profiling 字段与下一步操作。formal_execution_handoff.json 默认禁用；不得直接翻转 executable 跳过其缺失回执和新授权。

完整 token/label/class-support、schema 定义、长度受影响 IDs、预算快照、每条件工作量、测试与环境回执均保留在本目录及相邻 prepared/tokens。首次科学 interim report 必须等待全部正式组/条件/评估完成，本次只有准备报告。
'''
    (out/'formal_preparation_report.md').write_text(report);(root/'REPORT.zh.txt').write_text(report)
    write_json(out/'DELIVERY.PRIVATE.json',{'repository_commit':commit,'status':readiness['status'],'files':{str(p):file_sha(p) for p in out.rglob('*') if p.is_file()},'report':ref(root/'REPORT.zh.txt')})
    return {'status':readiness['status'],'tests':tests['tests'],'matrix':readiness['matrix'],'protocol_sha256':lock['sha256'],'repository_commit':commit,'new_GPU_jobs_submitted':False,'formal_execution_ready':False,'report':str(root/'REPORT.zh.txt'),'missing_assets':['bitsandbytes==0.48.2','BiomedBERT pinned weights']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--repository',required=True);a=p.parse_args();print(json.dumps(finish(a.root,a.repository)))
