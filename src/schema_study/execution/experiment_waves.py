"""WP-F1P: deterministic, model-free planning; never submits or mutates resources."""
from __future__ import annotations
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
from schema_study.execution.resource_contract import digest, require
from schema_study.execution.experiment_governance import read_bound, file_hash, validate_profile_measurement
from schema_study.extraction.joint_extraction import validate_configuration

VERSION = 'formal-wave-planning/1.0.0'
SPLITS = ('biored/test', 'bc8/bc8')
AXES = ('E0/P3','E1/P3','E3/P3','E4/P3','E5/P3','E2/P0','E2/P1','E2/P2')
COUNTS = {'biored/train':18725,'biored/dev':6007,'biored/test':6275,'bc8/bc8':26590}
SEMANTIC_STAGES = ('finding_localisation','atomic_source_decomposition','linguistic_certainty',
                   'semantic_support','semantic_completeness','retained_information_coverage',
                   'certainty_dependent_extraction')

def wave(cell):
    return 1 if cell == 'E2/P3' else 2 if cell in AXES else 3

def validate_matrix(matrix):
    require(len(matrix)==72 and len({c['condition_id'] for c in matrix})==72,'Require frozen 72-condition frame')
    cells={f'E{e}/P{p}' for e in range(6) for p in range(4)}
    for group in 'ABC':
        rows=[c for c in matrix if c['group']==group]
        require(len(rows)==24 and {c['granularity'] for c in rows}==cells,'Incomplete group frame')
        require(all(c['granularity']==c['entity_level']+'/'+c['predicate_level'] for c in rows),'Inconsistent granularity')
        require(all(c.get('seed')==13 for c in rows if group!='A'),'Training seed changed')
    require(len({c['protocol_sha256'] for c in matrix})==1,'Mixed protocol')

def build_plan(matrix, workload, configurations, operations, token_statistics):
    """Consume frozen manifests; never construct another scientific sample."""
    validate_matrix(matrix)
    require(workload['matrix_sha256_canonical']==digest(matrix),'Workload matrix differs')
    require(workload['token_statistics_sha256_canonical']==digest(token_statistics),'Token inventory differs')
    for g in 'ABC':validate_configuration(configurations[g],g)
    rows={r['condition_id']:r for r in workload['conditions']}
    require(set(rows)=={c['condition_id'] for c in matrix},'Workload coverage differs')
    ops={o['operation_id']:o for o in operations}
    require(len(ops)==len(operations)==240,'Frozen operation coverage differs')
    nodes=[];conditions=[];components=[]
    def node(key,kind,deps=(),**extra):
        nodes.append({'id':key,'kind':kind,'depends_on':list(deps),'executable':False,**extra});return key
    node('formal.resource_envelope','external_approval')
    node('storage.retention','external_capacity_and_retention')
    for g in 'ABC':
        node(g+'.assets','accepted_environment_model_identity')
        node(g+'.inference_hardware','accepted_inference_hardware',[g+'.assets'])
        if g!='A':node(g+'.training_resume','accepted_training_and_fresh_process_resume',[g+'.assets'])
    for c in sorted(matrix,key=lambda c:(wave(c['granularity']),c['granularity'],c['group'])):
        cid,g,cell=c['condition_id'],c['group'],c['granularity'];w=rows[cid];cfg=configurations[g]
        require(w['configuration_sha256']==digest(cfg),'Frozen configuration differs')
        selected=[o for o in operations if o['condition_id']==cid]
        required={('evaluate','test'),('evaluate','bc8')}|({('train',None),('evaluate','dev')} if g!='A' else set())
        require({(o['mode'],o.get('split')) for o in selected}==required and len(selected)==len(required),'Operation schedule differs')
        for o in selected:
            require(o['group']==g and o.get('condition_sha256') and o['config_sha256']==digest(cfg),'Operation identity differs')
        require(len({o['condition_sha256'] for o in selected})==1,'Mixed condition manifests')
        inputs=node(cid+'.inputs','exact_input_manifests',condition_id=cid)
        deps=[inputs,'formal.resource_envelope','storage.retention',g+'.assets']
        checkpoint=None
        t=w['training'];checkpoint_steps=[]
        if t:
            n=COUNTS['biored/train'];per=math.ceil(n/cfg['scientific']['effective_batch_size']);epochs=cfg['scientific']['epochs']
            require(t['epochs']==epochs and t['optimizer_steps']==per*epochs and t['training_examples']==n*epochs,'Training schedule changed')
            checkpoint_steps=sorted(set(range(cfg['runtime']['checkpoint_interval_steps'],per*epochs,cfg['runtime']['checkpoint_interval_steps']))|{per*e for e in range(1,epochs+1)})
            base=node(cid+'.initialise','independent_original_base',deps+[g+'.training_resume'],cross_condition_state=False)
            previous=base
            for epoch in range(1,epochs+1):
                previous=node(cid+f'.epoch{epoch}.train','training_epoch',[previous],condition_id=cid,epoch=epoch,
                              operation_id=next(o['operation_id'] for o in selected if o['mode']=='train'),embedded_in_training_lifecycle=True,
                              optimizer_step_start=(epoch-1)*per,optimizer_step_stop=epoch*per,candidates=n)
                if g=='C':previous=node(cid+f'.epoch{epoch}.dev','development_selection',[previous],condition_id=cid,epoch=epoch,candidates=6007,embedded_in_training_lifecycle=True)
            chosen=node(cid+'.select','frozen_checkpoint_selection',[previous],rule=cfg['scientific']['checkpoint_selection'])
            checkpoint=node(cid+'.checkpoint','accepted_immutable_checkpoint',[chosen],condition_id=cid)
            deps.append(checkpoint)
        accepted_splits=[]
        for split in (('biored/dev',) if g!='A' else ())+SPLITS:
            op=next(o for o in selected if o['mode']=='evaluate' and o['split']==split.split('/')[1])
            run=node(op['operation_id'],'prediction',deps+[g+'.inference_hardware'],condition_id=cid,split=split,
                     operation_ref=copy.deepcopy(op),priority=0 if split=='biored/dev' else 1 if split=='biored/test' else 2)
            accepted_splits.append(node(run+'.accept','strict_output_acceptance_and_evaluation',[run],condition_id=cid,split=split))
            if split=='biored/dev':deps.append(run+'.accept')
        node(cid+'.complete','scientific_condition_complete',accepted_splits,condition_id=cid)
        for split in SPLITS:node(cid+'.semantic.'+split,'incremental_semantic_processing',[cid+'.evaluate.'+split.split('/')[1]+'.accept'],condition_id=cid,split=split,final_union=False)
        conditions.append({'condition':copy.deepcopy(c),'wave':wave(cell),'operation_ids':[o['operation_id'] for o in selected],
                           'checkpoint_required':g!='A','checkpoint_steps':checkpoint_steps,'checkpoint_selection':cfg['scientific'].get('checkpoint_selection'),
                           'required_splits':list((('biored/dev',) if g!='A' else ())+SPLITS),
                           'configuration_sha256':digest(cfg),'scientific_configuration_sha256':digest(cfg['scientific']),
                           'condition_manifest_sha256':selected[0]['condition_sha256'],
                           'initialisation':'original_base_seed13_no_cross_condition_state' if g!='A' else 'shared_exact_base_inference',
                           'status':'PLANNED_DISABLED'})
        def component(kind,split,count,processed,steps=0,windows=None,outputs=None,**extra):
            components.append({'id':cid+':'+kind,'condition_id':cid,'group':g,'granularity':cell,'kind':kind,'split':split,
                'candidate_presentations':count,'processed_input_tokens':processed,'optimizer_steps':steps,'encoder_window_calls':windows,
                'output_tokens_bound':outputs,'cost':None,**extra})
        enc=token_statistics['encoder_by_condition'][cell] if g=='C' else None
        if t:
            component('training','biored/train',t['training_examples'],t['training_forward_tokens'],t['optimizer_steps'],
                      enc['biored/train']['window_counts']['total']*t['epochs'] if enc else None)
            if g=='C':component('epoch_development','biored/dev',t['development_selection_forward_examples'],t['development_selection_forward_tokens'],
                               windows=enc['biored/dev']['window_counts']['total']*t['epochs'])
            component('checkpoint_io',None,0,0,writes=len(checkpoint_steps))
        for e in w['formal_evaluation']+w['development_reporting_evaluation']:
            require(e['examples']==COUNTS[e['split']],'Evaluation population changed')
            component('final_development' if e['split']=='biored/dev' else e['split'],e['split'],e['examples'],e['processed_input_tokens'],
                      windows=enc[e['split']]['window_counts']['total'] if enc else None,outputs=e['output_tokens_bound'])
    ids={n['id'] for n in nodes};require(len(ids)==len(nodes) and all(set(n['depends_on'])<=ids for n in nodes),'Broken graph')
    # Topological construction is deliberate; an independent track has no cross-track barrier.
    seen=set()
    for n in nodes:require(set(n['depends_on'])<=seen,'Graph is cyclic or unordered');seen.add(n['id'])
    totals={'formal_evaluation_instances':sum(x['candidate_presentations'] for x in components if x['kind'] in SPLITS),
            'supervised_final_development_instances':sum(x['candidate_presentations'] for x in components if x['kind']=='final_development'),
            'C_epoch_development_instances':sum(x['candidate_presentations'] for x in components if x['kind']=='epoch_development')}
    require(totals=={'formal_evaluation_instances':2366280,'supervised_final_development_instances':288336,'C_epoch_development_instances':1441680},'Formal totals changed')
    return {'format':VERSION,'matrix_sha256':digest(matrix),'conditions':conditions,'nodes':nodes,'components':components,'totals':totals,
        'waves':[{'wave':i,'condition_ids':[x['condition']['condition_id'] for x in conditions if x['wave']==i],
                  'cross_group_barrier':False,'priority_only':True} for i in (1,2,3)],
        'reporting_states':['technical_progress','wave1_native','wave12_axes','full_factorial'],
        'allocation_assignment':None,'executable':False,'canonical_resource_mutations':False,
        'boundaries':{'training':'existing optimizer/checkpoint cursor; no arbitrary example or epoch truncation',
                      'inference':'existing immutable PredictionStore and hash-bound resume inventory; accepted requests never rerun'},
        'interfaces':{'runtime':'formal_governance_v2 + formal_tracks_v2','resource':'ResourceLedger v2.1',
                      'incremental_predictions':'PredictionStore.import_resume / snapshot_predictions','semantic':'integrated_semantics.expected_slot / semantic_evaluation.evaluation_population'}}

def ready_nodes(plan, completed, accepted_external):
    """Readiness projection only, not permission to execute; no wave barriers."""
    known={n['id'] for n in plan['nodes']};require((set(completed)|set(accepted_external))<=known,'Unknown dependency receipt')
    done=set(completed)|set(accepted_external)
    return [n['id'] for n in plan['nodes'] if n['id'] not in done and n['kind'] not in
            ('external_approval','external_capacity_and_retention','accepted_environment_model_identity','accepted_inference_hardware','accepted_training_and_fresh_process_resume','exact_input_manifests')
            and set(n['depends_on'])<=done]

def cost_interface(plan):
    return {'format':'formal-cost-interface/1','matrix_sha256':plan['matrix_sha256'],'values':estimate_costs(plan),
        'measurement_contract':{'profile':'formal-measurement-v1 (validated by formal_governance_v2)',
            'binding_fields':['group','operation','model_revision','scientific_configuration_sha256','runtime_identity','environment_sha256','effective_config_sha256'],
            'coverage':'explicit condition IDs per measurement, with measured_condition_ids and extrapolation_reason for others; no cross-group reuse',
            'rate_contract':'each component/scenario supplies basis, seconds_per_unit, timing_scope=compute_only; basis is optimizer_steps or processed_input_tokens for training, processed_input_tokens or encoder_window_calls for C inference, candidate_presentations or processed_input_tokens for Qwen with explicit length/output assumptions',
            'required_overheads':['initialisation_seconds','checkpoint_write_seconds','checkpoint_read_seconds','publication_seconds'],
            'scenarios':['central','conservative'],'unmeasured':None,'no_obsolete_BF16_extrapolation':True},
        'storage_contract':{'format':'formal-retention-v1','required':['accepted','evidence_sha256','available_bytes','peak_required_bytes','preserve_selected_final','preserve_latest_and_previous_resume','preserve_predictions_and_provenance'],
                            'deletion_authorised':False,'default_full_checkpoint_storage_requires_capacity_review':True},
        'packing_contract':{'function':'pack_allocations','requires':'existing immutable atomic units, exact model/adapter/runtime identities, accepted evidence-bound cost estimates and permitted walltime; costs must include checkpoint/publication overhead',
                            'training':'fresh independent conditions each pay initialization; resume segments bind same-condition checkpoint and cursor',
                            'inference':'compatible units share a load; incompatible adapter/model identity starts another allocation',
                            'oversized_unit':'explicit checkpoint/request-boundary segmentation required, never silently omit'},
        'approval':None,'maximum_reservation_gpu_seconds':None,'executable':False}

def number(x):
    return type(x) in (int,float) and math.isfinite(x) and x>=0

def estimate_costs(plan, receipts=(), runtime_bindings=None, *, historical_gpu_seconds=None):
    """Estimates are not measurements or reservations; missing terms stay null."""
    runtime_bindings=runtime_bindings or {};by_id={c['condition']['condition_id']:c for c in plan['conditions']};index={}
    for receipt in receipts:
        g,op=receipt['profile']['group'],receipt['profile']['operation'];binding=runtime_bindings[g+':'+op]
        validate_profile_measurement(receipt['profile'],expected_identity=binding['execution_identity'],operation=op)
        require(receipt['profile']['environment_sha256']==binding['environment_sha256'] and receipt['profile']['effective_config_sha256']==binding['effective_config_sha256'],'Accepted runtime binding differs')
        require(receipt['runtime_identity']==binding['runtime_identity'],'Hardware/backend identity differs')
        for cid in receipt['condition_ids']:
            c=by_id[cid];require(c['condition']['group']==g and receipt['scientific_configuration_sha256']==c['scientific_configuration_sha256'] and receipt['model_revision']==c['condition']['model_revision'],'Cross-track/config/model timing prohibited')
            require(cid in receipt['measured_condition_ids'] or bool(receipt.get('extrapolation_reason')),'Unlabelled cross-condition extrapolation')
            for kind in receipt['rates']:
                require((kind=='training')==(op=='training') or kind=='checkpoint_io','Training/inference rate mixed')
                key=(cid,kind);require(key not in index,'Ambiguous measurement');index[key]=receipt
    results=[]
    for component in plan['components']:
        receipt=index.get((component['condition_id'],component['kind']));values={};bases={}
        for scenario in ('central','conservative'):
            value=None
            if receipt:
                rate=receipt['rates'][component['kind']][scenario];basis=rate['basis'];unit=rate['seconds_per_unit']
                require(number(unit) and rate['timing_scope']=='compute_only','Invalid timing scope/rate')
                allowed={'writes'} if component['kind']=='checkpoint_io' else {'optimizer_steps','processed_input_tokens'} if component['kind']=='training' else {'processed_input_tokens','encoder_window_calls'} if component['group']=='C' else {'candidate_presentations','processed_input_tokens'}
                require(basis in allowed and number(component.get(basis)),'Wrong model-specific workload basis')
                if component['group'] in 'AB' and component['kind'] not in ('training','checkpoint_io'):
                    require(bool(rate.get('input_length_basis')) and bool(rate.get('output_length_basis')),'Qwen length assumptions missing')
                value=component[basis]*unit;bases[scenario]=basis
            values[scenario+'_gpu_hours']=None if value is None else value/3600
        if receipt:require(values['conservative_gpu_hours']>=values['central_gpu_hours'],'Conservative cost below central')
        results.append({**component,**values,'evidence_sha256':receipt['profile']['evidence_sha256'] if receipt else None,
            'basis':bases or None,'status':'MEASURED_RATE_EXTRAPOLATION' if receipt else 'PENDING_MEASUREMENT',
            'coverage':'measured_condition' if receipt and component['condition_id'] in receipt['measured_condition_ids'] else 'explicit_extrapolation' if receipt else None})
    per=[]
    for cid in by_id:
        items=[x for x in results if x['condition_id']==cid]
        per.append({'condition_id':cid,**{s+'_compute_and_checkpoint_gpu_hours':sum(x[s+'_gpu_hours'] for x in items) if all(x[s+'_gpu_hours'] is not None for x in items) else None for s in ('central','conservative')},
                    'loading_overhead_gpu_hours':None,'packing_required_for_total':True})
    return {'components':results,'per_condition':per,'historical_gpu_seconds':historical_gpu_seconds,
            'total_gpu_hours':None,'maximum_reservation_gpu_seconds':None,'cumulative_project_required_gpu_seconds':None,
            'completion_time_scenarios':None,'reason':'Allocation packing and measured initialization/checkpoint/read/publication costs required; no missing value replaced by zero','execution_authorised':False}

def pack_allocations(units, estimates, *, limit_seconds, stop_margin_seconds, retention):
    """Pack existing atomic units, not candidates; proposal only, never a controller."""
    require(type(limit_seconds)is int and limit_seconds>0 and limit_seconds%60==0,'Whole-minute allocation limit required')
    require(number(stop_margin_seconds) and stop_margin_seconds<limit_seconds,'Invalid stop margin')
    require(retention.get('format')=='formal-retention-v1' and retention.get('accepted') is True and retention.get('evidence_sha256'),'Accepted storage evidence required')
    require(all(retention.get(k) is True for k in ('preserve_selected_final','preserve_latest_and_previous_resume','preserve_predictions_and_provenance')),'Retention loses required artifacts')
    require(number(retention['available_bytes']) and number(retention['peak_required_bytes']) and retention['peak_required_bytes']<=retention['available_bytes'],'Storage capacity insufficient')
    require(len({u['unit_id'] for u in units})==len(units),'Duplicate atomic units')
    packs=[];current=None;skipped=[]
    for u in units:
        if u.get('completed_receipt'):
            require(u['completed_receipt']['unit_sha256']==digest({k:v for k,v in u.items() if k!='completed_receipt'}) and u['completed_receipt'].get('accepted') is True,'Completed receipt mismatch')
            skipped.append(u['unit_id']);continue
        m=estimates.get(u['unit_id'])
        if m is None:
            packs.append({'unit_ids':[u['unit_id']],'state':'PENDING_MEASUREMENT','maximum_gpu_seconds':None});current=None;continue
        require(m.get('unit_sha256')==digest(u) and m.get('evidence_sha256') and m.get('accepted_runtime') is True,'Unbound unit estimate')
        require(u['mode'] in ('inference','training') and u.get('execution_identity') and u.get('population_sha256'),'Exact packing identity absent')
        for s in ('central','conservative'):
            require(all(number(m[s][k]) for k in ('work_seconds','load_seconds','checkpoint_read_seconds','checkpoint_write_seconds','publication_seconds')),'Missing overhead estimate')
        require(all(m['conservative'][k]>=m['central'][k] for k in m['central']),'Invalid conservative estimate')
        fixed={s:m[s]['load_seconds'] for s in ('central','conservative')}
        variable={s:sum(m[s][k] for k in ('work_seconds','checkpoint_read_seconds','checkpoint_write_seconds','publication_seconds')) for s in fixed}
        compatible=current is not None and current['mode']==u['mode'] and (current['execution_identity']==u['execution_identity'] or
            (u['mode']=='training' and u.get('hardware_identity') is not None and current.get('hardware_identity')==u['hardware_identity']))
        share=compatible and u['mode']=='inference' and current['load_seconds']==fixed and m.get('model_reuse_evidence_sha256') is not None and current.get('model_reuse_evidence_sha256')==m['model_reuse_evidence_sha256']
        increment={s:variable[s]+(0 if share else fixed[s]) for s in fixed}
        isolated=math.ceil((fixed['conservative']+variable['conservative']+stop_margin_seconds)/60)*60
        if isolated>limit_seconds:
            packs.append({'unit_ids':[u['unit_id']],'state':'REQUIRES_EXISTING_BOUNDARY_SEGMENTATION','maximum_gpu_seconds':None,'isolated_seconds':isolated});current=None;continue
        if not compatible or math.ceil((current['conservative_seconds']+increment['conservative']+stop_margin_seconds)/60)*60>limit_seconds:
            current={'unit_ids':[],'state':'DISABLED_PROPOSAL','mode':u['mode'],'execution_identity':u['execution_identity'],'hardware_identity':u.get('hardware_identity'),
                     'model_reuse_evidence_sha256':m.get('model_reuse_evidence_sha256'),'ordered_execution_identities':[],
                     'load_seconds':fixed,'central_seconds':0,'conservative_seconds':0,'evidence':[],
                     'central_loading_seconds':0,'conservative_loading_seconds':0}
            packs.append(current);increment={s:variable[s]+fixed[s] for s in fixed}
        current['unit_ids'].append(u['unit_id']);current['evidence'].append(m['evidence_sha256'])
        current['ordered_execution_identities'].append(u['execution_identity'])
        for s in fixed:
            current[s+'_seconds']+=increment[s]
            current[s+'_loading_seconds']+=increment[s]-variable[s]
        current['maximum_gpu_seconds']=math.ceil((current['conservative_seconds']+stop_margin_seconds)/60)*60
    return {'format':'formal-allocation-plan/1','allocations':packs,'completed_not_rerun':skipped,'executable':False,'retention_evidence_sha256':retention['evidence_sha256']}

def resource_projection(packing, *, historical_gpu_seconds, permitted_concurrency, queue_delay_seconds=None, efficiency=None):
    require(number(historical_gpu_seconds) and type(permitted_concurrency)is int and permitted_concurrency>=1,'Explicit resource scenario required')
    a=packing['allocations'];complete=all(x['state']=='DISABLED_PROPOSAL' for x in a)
    total=sum(x['maximum_gpu_seconds'] for x in a) if complete else None
    costs={s:sum(x[s+'_seconds'] for x in a)/3600 if complete else None for s in ('central','conservative')}
    times=[]
    for workers in range(1,permitted_concurrency+1):
        ideal=max(sum(x['central_seconds'] for x in a)/workers,max((x['central_seconds'] for x in a),default=0)) if complete else None
        # This is an optimistic bound: dependencies and queue uncertainty are not inferred.
        realistic=None
        if ideal is not None and queue_delay_seconds is not None and efficiency is not None:
            require(number(queue_delay_seconds) and 0<efficiency<=1,'Invalid scenario assumptions');realistic=ideal/efficiency+queue_delay_seconds
        times.append({'workers':workers,'ideal_lower_bound_hours':None if ideal is None else ideal/3600,'illustrative_elapsed_hours':None if realistic is None else realistic/3600,'dependency_schedule_not_measured':True})
    return {'central_gpu_hours':costs['central'],'conservative_gpu_hours':costs['conservative'],'maximum_reservation_gpu_seconds':total,
        'cumulative_project_required_gpu_seconds':None if total is None else historical_gpu_seconds+total,'completion_time_scenarios':times,'executable':False,'not_current_budget_authority':True}

def reusable_development(receipt, expected):
    """Scalar epoch-selection F1 is insufficient for full final dev reporting."""
    fields=('condition_id','checkpoint_sha256','dataset_sha256','population_sha256','configuration_sha256','evaluation_contract_sha256')
    return bool(receipt and receipt.get('accepted') is True and receipt.get('complete_population') is True and receipt.get('full_joint_metrics') is True
                and receipt.get('prediction_inventory_sha256') and all(expected.get(k) and receipt.get(k)==expected[k] for k in fields))

def reporting_snapshot(plan, receipts=(), checkpoints=(), *, elapsed_hours=None, semantic_complete=False):
    """Accepted-summary interface; execution acceptance owns content verification."""
    rows={x['condition']['condition_id']:x for x in plan['conditions']};accepted={};cp={}
    for x in checkpoints:
        cid=x['condition_id'];require(cid in rows and cid not in cp,'Unknown/duplicate checkpoint')
        require(rows[cid]['checkpoint_required'],'A has no trained checkpoint')
        if x.get('accepted') is True and x.get('artifact_sha256') and x.get('selection_rule')==rows[cid]['checkpoint_selection']:cp[cid]=x
    for x in receipts:
        cid=x['condition_id'];require(cid in rows and x['split'] in rows[cid]['required_splits'],'Result outside frame')
        key=(cid,x['split']);require(key not in accepted,'Duplicate accepted split')
        if not (x.get('accepted') is True and x.get('complete_population') is True and x.get('purpose')=='formal_execution' and x.get('synthetic') is False):continue
        require(x.get('matrix_sha256')==plan['matrix_sha256'] and x.get('configuration_sha256')==rows[cid]['configuration_sha256'] and x.get('evidence_sha256') and x.get('population_sha256'),'Result identity mismatch')
        require(x.get('candidate_count')==COUNTS[x['split']],'Incomplete candidate denominator')
        if rows[cid]['checkpoint_required']:
            if cid not in cp:continue
            require(x.get('checkpoint_sha256')==cp[cid]['artifact_sha256'],'Result uses another checkpoint')
        accepted[key]=x
    complete=[cid for cid,row in rows.items() if all((cid,s) in accepted for s in row['required_splits'])]
    groups={i:[x['condition']['condition_id'] for x in plan['conditions'] if x['wave']<=i] for i in (1,2,3)}
    state='full_factorial' if set(groups[3])<=set(complete) else 'wave12_axes' if set(groups[2])<=set(complete) else 'wave1_native' if set(groups[1])<=set(complete) else 'technical_progress'
    pairs=[];axes=[]
    for cell in sorted({r['condition']['granularity'] for r in rows.values()}):
        frame=[cid for cid,r in rows.items() if r['condition']['granularity']==cell]
        for a,b in itertools.combinations(sorted(frame),2):
            for split in SPLITS:
                x,y=accepted.get((a,split)),accepted.get((b,split));valid=bool(x and y and x['population_sha256']==y['population_sha256'])
                pairs.append({'conditions':[a,b],'split':split,'available':valid,'scope':'same-schema matched cross-group comparison','metrics':None})
    for g in 'ABC':
        for cell in AXES:
            ids=[cid for cid,r in rows.items() if r['condition']['group']==g and r['condition']['granularity'] in (cell,'E2/P3')]
            for split in SPLITS:
                pair=[accepted.get((cid,split)) for cid in sorted(ids)]
                available=all(pair) and pair[0]['population_sha256']==pair[1]['population_sha256']
                axes.append({'conditions':sorted(ids),'split':split,'complete_native_outputs':bool(available),
                             'common_space_evaluation_required':True,'scope':'predefined granularity contrast; use existing legal projection and paired document analysis'})
    return {'format':'formal-interim-progress/1','state':state,'elapsed_hours':elapsed_hours,'report_due_at_24h':elapsed_hours is not None and elapsed_hours>=24,
        'complete_conditions':complete,'accepted_checkpoints':list(cp.values()),'complete_splits':[{'condition_id':c,'split':s,'receipt':v} for (c,s),v in accepted.items()],
        'missing':[{'condition_id':cid,'splits':[s for s in row['required_splits'] if (cid,s) not in accepted],'checkpoint_missing':row['checkpoint_required'] and cid not in cp} for cid,row in rows.items() if cid not in complete],
        'available_comparisons':[x for x in pairs if x['available']],'unavailable_comparisons':[x for x in pairs if not x['available']],'main_axis_comparisons':axes,
        'full_conventional_matrix_complete':state=='full_factorial','final_project_report_complete':state=='full_factorial' and semantic_complete is True,
        'valid_conclusions':'Accepted complete splits and predefined available comparisons only; no full factorial claim until complete. Native granularity metrics are not directly comparable across label spaces.',
        'missing_metrics':None,'held_out_performance_changes_priorities':False,'guaranteed_24h_condition_count':None}

def semantic_frame(plan):
    return {'format':'formal-semantic-frame/1','matrix_sha256':plan['matrix_sha256'],'scientific_condition_slots':72,
        'conditions':[x['condition']['condition_id'] for x in plan['conditions']], 'splits':list(SPLITS),
        'candidate_condition_slots':plan['totals']['formal_evaluation_instances'],'stages':list(SEMANTIC_STAGES),
        'incremental_dependencies':'accepted immutable prediction inventory + fixed source/finding identities + separately approved semantic execution',
        'execution_slot_adapter':'integrated_semantics.expected_slot(candidate_id, granularity, population_id, schema_id, full_execution_identity)',
        'execution_identity_required':['group','condition_id','model_revision','checkpoint_sha256_or_none','prompt_or_encoder_contract','seed','environment_identity'],
        'final_observed_positive_union':{'freeze_allowed_now':False,'requires':'accepted complete prediction coverage for all 72 conditions in the predefined corpus frame; retain invalid outputs in coverage; no missing/runtime failure slots'},
        'fixed_source_sampling':'reuse existing semantic source frame and matched sampling; no selection by early held-out model performance',
        'evaluator_interfaces':['integrated_semantics.prediction_adapter','semantic_evaluation.evaluation_population','semantic_evaluation.atomic_pair_plan','semantic_evaluation.coverage_summary'],
        'evaluator_execution_authorised':False}

def semantic_union_readiness(plan, split, receipts, checkpoints):
    require(split in SPLITS,'Union corpus outside frozen frame')
    report=reporting_snapshot(plan,receipts,checkpoints)
    complete={x['condition_id'] for x in report['complete_splits'] if x['split']==split}
    required={x['condition']['condition_id'] for x in plan['conditions']}
    return {'split':split,'frame_sha256':digest(sorted(required)),'complete_conditions':sorted(complete),
            'missing_conditions':sorted(required-complete),'may_freeze_observed_positive_union':complete==required,
            'interim_union_is_provisional':complete!=required,'source_sampling_must_remain_fixed':True}

def integrate_cost_handoff(plan, bundle):
    """Single future entry point; evidence adapters, no new planning implementation."""
    require(bundle['format']=='formal-measured-cost-handoff/1' and bundle['matrix_sha256']==plan['matrix_sha256'],'Cost handoff frame differs')
    costs=estimate_costs(plan,bundle['measurements'],bundle['runtime_bindings'],historical_gpu_seconds=bundle['historical_gpu_seconds'])
    known={x['condition']['condition_id'] for x in plan['conditions']}
    evidence={r['profile']['evidence_sha256'] for r in bundle['measurements']}
    require(all(u.get('condition_id') in known for u in bundle['atomic_units']),'Packing unit outside condition frame')
    require(all(m['evidence_sha256'] in evidence for m in bundle['unit_estimates'].values()),'Packing estimate lacks validated measurement')
    component_map={c['id']:c for c in plan['components']};scope=set(bundle['scope_component_ids'])
    require(bool(scope) and scope<=set(component_map),'Cost scope outside frozen work')
    covered={k:{} for k in scope}
    fields=('candidate_presentations','processed_input_tokens','optimizer_steps','encoder_window_calls','writes')
    for unit in bundle['atomic_units']:
        require(bool(unit.get('component_work')),'Exact atomic component workload mapping required')
        for key,counts in unit['component_work'].items():
            require(key in scope and component_map[key]['condition_id']==unit['condition_id'],'Atomic work mapped to another condition')
            for field in fields:
                if component_map[key].get(field) is not None:
                    require(type(counts.get(field))is int and counts[field]>=0,'Missing exact atomic work counts')
                    covered[key][field]=covered[key].get(field,0)+counts[field]
    require(all(all(covered[k].get(f)==component_map[k][f] for f in fields if component_map[k].get(f) is not None) for k in scope),'Atomic packing dropped or duplicated frozen work')
    packing=pack_allocations(bundle['atomic_units'],bundle['unit_estimates'],limit_seconds=bundle['allocation_limit_seconds'],
                             stop_margin_seconds=bundle['stop_margin_seconds'],retention=bundle['retention'])
    projection=resource_projection(packing,historical_gpu_seconds=bundle['historical_gpu_seconds'],permitted_concurrency=bundle['permitted_concurrency'],
                                   queue_delay_seconds=bundle.get('queue_delay_seconds'),efficiency=bundle.get('efficiency'))
    return {'format':'formal-integrated-cost-plan/1','costs':costs,'packing':packing,'projection':projection,
            'projection_scope_condition_ids':sorted({u['condition_id'] for u in bundle['atomic_units']}),
            'projection_is_full_matrix':scope==set(component_map),'projection_scope_components':sorted(scope),
            'cost_handoff_sha256':digest(bundle),'executable':False,'formal_approval_required':True}

def compile_from_handoff(root):
    root=Path(root);h=json.loads((root/'handoff/formal_execution_handoff.json').read_text())
    matrix=read_bound(h['formal_refs']['matrix']);dataset=read_bound(h['formal_refs']['dataset']);read_bound(h['formal_refs']['protocol'])
    require(dataset['counts']==COUNTS,'Frozen dataset counts changed')
    configs={g:read_bound(ref) for g,ref in h['model_configs'].items()}
    ops=read_bound(h['prepared_operation_specifications']);work=json.loads((root/'handoff/expected_workload.PRIVATE.json').read_text());stats=json.loads((root/'token_statistics.PRIVATE.json').read_text())
    require(work['dataset_manifest_sha256_canonical']==digest(dataset),'Dataset work identity differs')
    corrections=[]
    for op in ops:
        frozen=read_bound(op['condition_ref']);c=next(c for c in matrix if c['condition_id']==op['condition_id'])
        correction=normalise_condition_binding(op,c,frozen)
        if correction:corrections.append(correction)
    plan=build_plan(matrix,work,configs,ops,stats)
    plan['operation_binding_corrections']=corrections
    plan['source_refs']={**h['formal_refs'],'operations':h['prepared_operation_specifications'],
        'workload':{'path':str(root/'handoff/expected_workload.PRIVATE.json'),'sha256':file_hash(root/'handoff/expected_workload.PRIVATE.json')},
        'token_statistics':{'path':str(root/'token_statistics.PRIVATE.json'),'sha256':file_hash(root/'token_statistics.PRIVATE.json')}}
    return plan

def normalise_condition_binding(operation, matrix_row, complete_condition):
    """Repair the historical compact-row digest only after exact file verification."""
    require(all(complete_condition.get(k)==v for k,v in matrix_row.items()),'Condition scientific fields differ')
    old=operation['condition_sha256'];full=digest(complete_condition)
    require(old in (digest(matrix_row),full),'Unknown historical condition identity')
    if old==full:return None
    correction={'operation_id':operation['operation_id'],'old_condition_sha256':old,'new_condition_sha256':full,
                'reason':'Runtime execution_inputs hashes the complete condition manifest, not its compact matrix row',
                'scientific_fields_unchanged':True,'original_operation_sha256':digest(operation)}
    operation['condition_sha256']=full
    return correction

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--formal-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--measured-cost-handoff',type=Path)
    args=p.parse_args(argv);plan=compile_from_handoff(args.formal_root);args.output.mkdir(parents=True,exist_ok=False)
    artifacts={'FORMAL_DEPENDENCY_GRAPH.PRIVATE.json':{'format':VERSION,'nodes':plan['nodes'],'executable':False},
        'FORMAL_WAVE_PLAN.PRIVATE.json':plan,'FORMAL_COST_INTERFACE.PRIVATE.json':cost_interface(plan),
        'SEMANTIC_FRAME.PRIVATE.json':semantic_frame(plan),'PROGRESS_24H_TEMPLATE.PRIVATE.json':reporting_snapshot(plan,elapsed_hours=24),
        'FORMAL_WORK_PACKAGE.DISABLED.PRIVATE.json':{'format':VERSION,'executable':False,'approval':None,'resource_reservation':None,'plan_sha256':digest(plan),'waves':plan['waves'],'requires':['actual_model_specific_hardware_acceptance','measured_costs','accepted_storage_retention','explicit_formal_envelope','canonical_exact_reservation']}}
    if args.measured_cost_handoff:artifacts['MEASURED_COST_PLAN.DISABLED.PRIVATE.json']=integrate_cost_handoff(plan,json.loads(args.measured_cost_handoff.read_text()))
    for name,value in artifacts.items():
        with (args.output/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'conditions':len(plan['conditions']),'wave_counts':[len(w['condition_ids']) for w in plan['waves']],'nodes':len(plan['nodes']),'totals':plan['totals'],'executable':False}))

if __name__=='__main__':main()
