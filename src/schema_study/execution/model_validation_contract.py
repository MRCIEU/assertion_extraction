"""WP-F0 readiness scope validators; ResourceLedger remains the only controller."""
from schema_study.execution.site_paths import SITE_ACCOUNT
from pathlib import Path
from schema_study.execution.resource_contract import digest, require, timestamp
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.resource_project_amendment import effective_project
from schema_study.execution.bp1_execution import digest as file_hash

def validate_authority(data,approval,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    project=effective_project(data)
    require(grant.get('state')=='approved' and grant.get('work_package_id')=='WP-F0','WP-F0 authority missing')
    require(grant['ledger_path']==approval['ledger_path'] and grant['project_id']==approval['project_id'],'WP-F0 project differs')
    require(grant['project_ceiling']==project['total_gpu_seconds']==21600 and 1<=grant['max_concurrency']<=project['max_concurrency']<=2,'WP-F0 project bounds differ')
    require(grant['maximum_additional_gpu_seconds']==10800 and grant['acquisition_byte_ceiling']==550000000,'WP-F0 ceilings differ')
    require(grant['maximum_attempts_per_logical_workload']==2 and grant['formal_experiments_authorised'] is False,'WP-F0 scope differs')
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])<=timestamp(project['valid_until'])
            and timestamp(approval['valid_until'])<=timestamp(grant['valid_until']),'WP-F0 validity differs')
    source=grant['source'];require(file_hash(Path(source['path']))==source['sha256'],'Researcher authority changed')
    permission=bound_document(grant['resource_permission'])
    require(permission['eligible'] is True and permission['account']==SITE_ACCOUNT and permission['partition']=='gpu'
            and permission['qos']=='normal' and permission['allowed_gres']==['gpu:rtx_3090:1']
            and permission['max_project_concurrency']>=grant['max_concurrency'],'WP-F0 resource permission absent')
    require(grant['resource_envelope'] in project['work_package_resource_envelopes'],'WP-F0 envelope not registered')
    envelope=bound_document(grant['resource_envelope'])
    require(envelope['maximum_additional_gpu_seconds']==10800 and envelope['state']=='approved','WP-F0 envelope differs')
    for phase in data['phases'].values():
        ref=phase['approval'].get('delegated_work_package')
        if ref and bound_document(ref).get('work_package_id')=='WP-F0':require(ref==approval['delegated_work_package'],'WP-F0 authority cannot reset')
    return grant

def validate_attempt(data,approval,profile,workload,proposal,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    require(digest(profile) in grant['permitted_profile_sha256'],'WP-F0 profile not bound')
    role=approval['delegated_workload'];require(role in grant['workloads'],'Unknown readiness workload')
    children=[p for p in data['phases'].values() if p['approval'].get('workload_scope')=='WP-F0C']
    require(not children or role not in ('C','C_eval'),'WP-F0C replaces unsubmitted legacy C probes; no duplicate Group C execution')
    scope=grant['workloads'][role]
    require(proposal.get('logical_workloads')==[role],'Readiness role differs')
    resource=profile['compatible_resources_by_mode'][scope['mode']][proposal['gpu_profile']]
    require(resource['walltime_seconds']==proposal['walltime_seconds'] and resource['gpus']==1
        and resource['gres']=='gpu:rtx_3090:1' and resource['account']==SITE_ACCOUNT and resource['partition']=='gpu'
        and resource['qos']=='normal' and resource['cpus']==4 and resource['memory_mib']==32768
        and resource['min_gpu_memory_mib']==23000,'Readiness resource request differs')
    require(timestamp(now)+proposal['walltime_seconds']<=timestamp(grant['valid_until']),'Readiness allocation exceeds lifetime')
    units=[u for u in workload['units'] if u['unit_id'] in proposal['unit_ids']]
    require(units and all(frozen_retry_key(u)==scope['frozen_units'].get(u['unit_id']) for u in units),'Readiness frozen inputs changed')
    require({k:v for k,v in proposal['identity'].items() if k!='repository_commit'}==scope['scientific_identity'],'Readiness scientific identity changed')
    require(all(c['dataset']=='biored' and c['split'] in ('train','dev') for u in units for c in u['conditions']),'Formal evaluation prohibited')
    prior=[];consumed=0
    for key,entry in data['entries'].items():
        if entry['state']=='released':continue
        phase=data['phases'][data['entry_phases'][key]]
        if phase['approval'].get('delegated_work_package')!=approval['delegated_work_package']:continue
        consumed+=entry['actual_gpu_seconds'] if entry['state']=='settled' else entry['reserved_gpu_seconds']
        if role in entry['proposal'].get('logical_workloads',[]):prior.append(key)
    from schema_study.execution.encoder_validation_contract import family_cost
    consumed=family_cost(data,approval['delegated_work_package'])
    require(consumed+proposal['walltime_seconds']<=10800,'WP-F0 package ceiling exceeded')
    limit=2
    if approval.get('attention_recovery_extension'):
        require(not approval.get('attempt_limit_extension'),'Competing attempt extensions')
        from schema_study.execution.attention_recovery_contract import validate_extension
        limit=validate_extension(approval,grant,proposal,workload,prior,now=now)
    elif approval.get('attempt_limit_extension'):
        from schema_study.execution.validation_attempt_extension import validate_extension
        limit=validate_extension(approval,grant,proposal,workload,prior,now=now)
    require(len(prior)<limit,'Readiness attempt limit exhausted')
    if prior:
        correction=approval.get('delegated_recovery',{})
        require(correction.get('corrective_action') and correction.get('previous_execution_id') in prior,'Specific correction required')
        bound_document(correction['evidence'])
        require(all(data['entries'][k]['state']=='settled' and data['entries'][k]['accounting']['state'] in
           {'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED','PREEMPTED','BOOT_FAIL','DEADLINE'} for k in prior),'Reconcile failed attempt before recovery')

def validate_runtime_plan(plan,refs):
    from schema_study.execution.resource_contract import validate_proposal, bind_workload
    require(plan.get('readiness_contract')=='wpf0-readiness-v1' and plan.get('executable') is True and plan.get('synthetic') is False,'Readiness execution disabled')
    require(refs['approval'].get('production_purpose')=='bounded_readiness' and refs['approval'].get('workload_scope')=='WP-F0','No formal phase permitted')
    q=refs['proposal'];require(q['execution_id']==plan['execution_id'] and q['identity']==plan['resource_identity'],'Readiness binding differs')
    validate_proposal(refs['approval'],q);bind_workload(refs['approval'],q,refs['workload'])
    require(plan['panel_sha256']==digest(refs['panel']) and plan['role'] in ('A','B','C','B_eval','C_eval'),'Panel/role differs')
    if plan.get('activation_policy') or plan.get('attention_policy') or plan.get('selected_case_indices') is not None or refs['approval'].get('attention_recovery_extension'):
        from schema_study.execution.attention_recovery_contract import validate_plan
        validate_plan(plan,refs)
    for case in refs['panel']['cases']:
        require(case['group']==plan['role'].split('_')[0],'Group differs')
        for row in case['rows']:
            require(row['dataset']=='biored' and row['split'] in ('train','dev'),'Formal split forbidden')
    return True
