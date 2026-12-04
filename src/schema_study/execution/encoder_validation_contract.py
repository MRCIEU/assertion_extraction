"""Nested WP-F0C authority; one canonical ledger, no new project budget."""
from schema_study.execution.site_paths import SITE_ACCOUNT
from pathlib import Path
from schema_study.execution.resource_contract import require, digest, timestamp, validate_proposal, bind_workload
from schema_study.execution.resource_project_amendment import effective_project
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.bp1_execution import digest as file_hash

def family_cost(data,parent_ref):
    from schema_study.execution.work_package_authority import bound_document
    total=0
    for key,e in data['entries'].items():
        if e['state']=='released':continue
        ref=data['phases'][data['entry_phases'][key]]['approval'].get('delegated_work_package')
        if ref and (ref==parent_ref or bound_document(ref).get('parent_authority')==parent_ref):
            total+=e['actual_gpu_seconds'] if e['state']=='settled' else e['reserved_gpu_seconds']
    return total

def validate_authority(data,approval,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    project=effective_project(data);parent=bound_document(grant['parent_authority'])
    require(grant.get('version')=='wpf0c-delegated-authority-v1' and grant.get('state')=='approved' and grant.get('work_package_id')=='WP-F0C','Missing explicit WP-F0C authority')
    require(grant['maximum_additional_gpu_seconds']==3600 and grant['maximum_attempts_per_logical_workload']==2 and grant['formal_experiments_authorised'] is False,'Group C scope expanded')
    require(parent['work_package_id']=='WP-F0' and parent['maximum_additional_gpu_seconds']==10800 and parent['resource_envelope'] in project['work_package_resource_envelopes'],'Parent envelope absent')
    require(grant['ledger_path']==parent['ledger_path']==approval['ledger_path'] and grant['project_id']==parent['project_id']==approval['project_id'],'Wrong project')
    require(project['total_gpu_seconds']==grant['project_ceiling']==21600 and project['max_concurrency']==grant['max_concurrency']==2,'Project limit changed')
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])<=timestamp(parent['valid_until'])<=timestamp(project['valid_until']) and timestamp(approval['valid_until'])<=timestamp(grant['valid_until']),'Authority expired')
    for key in ('source','specification'):
        ref=grant[key];require(file_hash(Path(ref['path']))==ref['sha256'],'Approval/specification changed')
    permission=bound_document(parent['resource_permission'])
    require(permission['eligible'] is True and permission['allowed_gres']==['gpu:rtx_3090:1'],'Institutional resource scope missing')
    for p in data['phases'].values():
        ref=p['approval'].get('delegated_work_package')
        if ref and bound_document(ref).get('work_package_id')=='WP-F0C':require(ref==approval['delegated_work_package'],'Cannot reset subpackage authority')
    return grant

def validate_attempt(data,approval,profile,workload,proposal,grant,*,now):
    require(approval['delegated_workload']=='C-combined' and proposal.get('logical_workloads')==['C-combined'],'Wrong workload')
    from schema_study.execution.validation_recovery import reduced_profile_permitted, validate_encoder_recovery
    require(reduced_profile_permitted(data,approval,profile,grant),'Profile not permitted')
    resource=profile['compatible_resources_by_mode']['lora'][proposal['gpu_profile']]
    require(resource['gres']=='gpu:rtx_3090:1' and resource['account']==SITE_ACCOUNT and resource['partition']=='gpu' and resource['qos']=='normal' and resource['cpus']==4 and resource['memory_mib']==32768 and resource['min_gpu_memory_mib']==23000 and resource['gpus']==proposal['gpus']==1,'Resource outside confirmed scope')
    require(resource['walltime_seconds']==proposal['walltime_seconds'] and timestamp(now)+proposal['walltime_seconds']<=timestamp(grant['valid_until']),'Allocation exceeds grant')
    recovery=approval.get('encoder_recovery')
    if recovery:validate_encoder_recovery(recovery,data=data,approval=approval,workload=workload,proposal=proposal)
    else:require({u['unit_id']:frozen_retry_key(u) for u in workload['units']}==grant['frozen_units'],'Frozen workload differs')
    require({k:v for k,v in proposal['identity'].items() if k!='repository_commit'}==grant['scientific_identity'],'Science differs')
    prior=[];spent=0
    for key,e in data['entries'].items():
        if e['state']=='released':continue
        a=data['phases'][data['entry_phases'][key]]['approval']
        if a.get('delegated_work_package')==grant['parent_authority'] and a.get('delegated_workload') in ('C','C_eval'):
            require(False,'Prior Group C execution must be reviewed; no overlapping legacy tests')
        if a.get('delegated_work_package')==approval['delegated_work_package']:
            prior.append(key);spent+=e['actual_gpu_seconds'] if e['state']=='settled' else e['reserved_gpu_seconds']
    require(spent+proposal['walltime_seconds']<=3600,'WP-F0C ceiling exceeded')
    require(family_cost(data,grant['parent_authority'])+proposal['walltime_seconds']<=10800,'Parent WP-F0 ceiling exceeded')
    require(len(prior)<2,'Attempt limit exhausted')
    if prior:
        from schema_study.execution.work_package_authority import bound_document
        c=approval.get('delegated_recovery',{});require(c.get('corrective_action') and c.get('previous_execution_id') in prior,'Specific correction required');bound_document(c['evidence'])
        if not recovery:require(all(data['entries'][k]['state']=='settled' and data['entries'][k]['accounting']['state'] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED','PREEMPTED','BOOT_FAIL','DEADLINE'} for k in prior),'Reconcile failure before recovery')

def validate_plan(plan,refs):
    require(plan.get('readiness_contract')=='wpf0c-readiness-v1' and plan.get('executable') is True and plan.get('synthetic') is False,'Disabled encoder workload')
    require(refs['approval']['workload_scope']=='WP-F0C' and refs['approval']['production_purpose']=='bounded_readiness','Formal execution forbidden')
    q=refs['proposal'];validate_proposal(refs['approval'],q);bind_workload(refs['approval'],q,refs['workload'])
    require(plan['execution_id']==q['execution_id'] and plan['resource_identity']==q['identity'] and plan['panel_sha256']==digest(refs['panel']),'Runtime binding differs')
    cases=refs['panel']['cases'];require([c['condition']['granularity'] for c in cases]==['E0/P0','E2/P3','E5/P3'],'Panel conditions differ')
    for i,c in enumerate(cases):
        require(c['group']=='C' and c['formal_schedule_steps']==11710 and c['configuration']['runtime']['gradient_accumulation_steps']==16 and c['configuration']['runtime']['micro_batch_size']==1,'Scientific training schedule differs')
        require(len(c['dev_rows'])==16 and len(c['rows'])==(2 if i==0 else 48) and len(c['selection_rows'])==(0 if i==0 else 4),'Population differs')
        require(c['reference_steps']==(0 if i==0 else 3) and c['resume_step']==(2 if i==2 else None),'Step schedule differs')
        require(all(x['dataset']=='biored' and x['split']=='train' for x in c['rows']) and all(x['dataset']=='biored' and x['split']=='dev' for x in c['dev_rows']+c['selection_rows']),'Held-out data forbidden')
    if plan.get('recovery_only'):
        from schema_study.execution.validation_recovery import validate_encoder_recovery
        require(plan['recovery_only']==refs['approval'].get('encoder_recovery'),'Recovery plan/authority differs')
        original,old_refs=validate_encoder_recovery(plan['recovery_only'],workload=refs['workload'],proposal=q)
        require(plan['panel_sha256']==original['panel_sha256'] and refs['panel']==old_refs['panel'],'Recovery panel changed')
        require(q['training_steps']==2 and q['training_examples']==32 and q['requests']==0 and q['output_tokens']==0,'Recovery workload expanded')
        return True
    require(q['training_steps']==7 and q['training_examples']==114 and q['requests']==56 and q['output_tokens']==0,'Full workload not counted')
    return True
