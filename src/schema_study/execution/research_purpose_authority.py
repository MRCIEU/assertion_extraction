"""Explicit sampled-study purpose limits inside the existing ResourceLedger."""
from schema_study.execution.resource_contract import digest,require,timestamp
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.resource_project_amendment import effective_project


def validate_existing_purpose_suballocation(data, grant, *, proposed_seconds=0):
    """A new fixed method spends a bounded remainder, never a fresh parent budget."""
    from schema_study.execution.work_package_authority import bound_document
    proof=bound_document(grant['existing_purpose_suballocation'])
    require(proof.get('approved') is True and proof.get('institutional_permission') is True,
            'Explicit suballocation permission absent')
    require(proof['confirmation']==grant['confirmation'] and proof['work_package_id']==grant['work_package_id']
            and proof['resource_envelope']==grant['resource_envelope'],'Suballocation identity differs')
    bucket=proof['budget_class'];maximum=proof['maximum_new_gpu_seconds']
    require(type(maximum) is int and maximum>0 and grant['purpose_ceilings']=={bucket:maximum}
            and grant['maximum_workers']==1 and grant['maximum_attempts']==1,
            'Suballocation must be one bounded independent attempt')
    phases=proof['historical_phase_sha256']
    require(len(phases)==len(set(phases)) and phases and set(phases)<=set(data['phases']),
            'Historical purpose phases absent')
    parent=bound_document(proof['parent_authority'])
    require(parent['resource_envelope']==grant['resource_envelope']
            and parent['bucket_ceilings'][bucket]==proof['parent_bucket_ceiling']
            and parent['work_package_id']==proof['parent_work_package_id'], 'Parent purpose identity differs')
    old_renewal=bound_document(parent['source_validation_renewal'])
    require(old_renewal['maximum_total_gpu_seconds']==proof['shared_purpose_ceiling']
            and old_renewal['budget_class']==bucket,'Historical renewal ceiling differs')
    for key in phases:
        a=data['phases'][key]['approval'];old=bound_document(a['delegated_work_package'])
        require(a['budget_class']==bucket and old['work_package_id']==parent['work_package_id']
                and old['source_validation_renewal']==parent['source_validation_renewal'],
                'Historical phase outside shared source purpose')
    total=shared=historical_actual=0
    for key,e in data['entries'].items():
        if e['state']=='released':continue
        phase_key=data['entry_phases'][key];a=data['phases'][phase_key]['approval']
        ref=a.get('delegated_work_package');other=bound_document(ref) if ref else {}
        own=other.get('work_package_id')==grant['work_package_id']
        cost=e['actual_gpu_seconds'] if e['state']=='settled' else e['reserved_gpu_seconds']
        sibling_ref = other.get('existing_purpose_suballocation')
        sibling = bound_document(sibling_ref) if sibling_ref else {}
        same_parent = (sibling.get('parent_work_package_id') == parent['work_package_id']
                       and sibling.get('budget_class') == bucket)
        if a.get('budget_class')==bucket and (own or same_parent or other.get('work_package_id')==parent['work_package_id']):
            total+=cost
        if same_parent:
            sibling_parent = bound_document(sibling['parent_authority'])
            own = own or sibling_parent['source_validation_renewal'] == parent['source_validation_renewal']
        family=(other.get('source_validation_renewal')==parent['source_validation_renewal']
                and other.get('work_package_id')==parent['work_package_id'])
        if own or family:shared+=cost
        if phase_key in phases and e['state']=='settled':historical_actual+=cost
    require(historical_actual>=proof['historical_actual_gpu_seconds'],'Historical consumption lost')
    require(shared+proposed_seconds<=proof['shared_purpose_ceiling'],'Shared source-purpose budget exceeded')
    require(total+proposed_seconds<=proof['parent_bucket_ceiling'],'Parent purpose budget exceeded')


def authority_root(reference):
    """Expiry-only renewal cannot reset the package's budgets or workload identity."""
    from schema_study.execution.work_package_authority import bound_document
    seen=set();current=reference
    for _ in range(8):
        key=digest(current);require(key not in seen,'Cyclic purpose renewal');seen.add(key)
        grant=bound_document(current);parent=grant.get('parent_authority')
        if parent is None:return current
        old=bound_document(parent);proof=bound_document(grant.get('renewal'))
        ignored={'parent_authority','renewal','valid_until'}
        require({k:v for k,v in grant.items() if k not in ignored}=={k:v for k,v in old.items() if k not in ignored},
                'Purpose renewal changed scientific or resource scope')
        require(proof.get('approved') is True and proof.get('institutional_permission') is True and
                proof.get('parent_authority')==parent and proof.get('work_package_id')==grant['work_package_id'] and
                proof.get('previous_valid_until')==old['valid_until'] and proof.get('valid_until')==grant['valid_until'] and
                timestamp(old['valid_until'])<timestamp(grant['valid_until']), 'Exact purpose renewal permission absent')
        current=parent
    require(False,'Purpose renewal ancestry too deep')


def validate_authority(data,approval,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    p=effective_project(data)
    require(grant.get('version')=='bounded-research-purpose-authority-v1' and grant.get('state')=='approved','Explicit research-purpose authority required')
    require(grant['project_id']==approval['project_id'] and grant['ledger_path']==approval['ledger_path'],'Wrong research project')
    require(grant['resource_envelope'] in p['work_package_resource_envelopes'],'Purpose envelope not recorded')
    envelope=bound_document(grant['resource_envelope']);confirmation=bound_document(grant['confirmation'])
    require(confirmation.get('approved') is True and envelope.get('state')=='approved','Researcher confirmation absent')
    if grant.get('existing_purpose_suballocation'):
        validate_existing_purpose_suballocation(data,grant)
    else:
        require(grant['purpose_ceilings']==envelope['purpose_subceilings'] and sum(grant['purpose_ceilings'].values())==envelope['maximum_additional_gpu_seconds'],'Purpose capacity differs')
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])<=timestamp(p['valid_until']),'Purpose authority expired')
    require(type(grant['maximum_workers']) is int and
            (grant.get('existing_purpose_suballocation') or grant['maximum_workers']==envelope['maximum_workers']) and
            1<=grant['maximum_workers']<=p['max_concurrency'], 'Worker ceiling differs')
    require((grant.get('existing_purpose_suballocation') or grant['maximum_attempts']==envelope['maximum_attempts_per_logical_allocation']) and grant['maximum_attempts'] in (1,2),'Attempt ceiling differs')
    require(approval['valid_until']==grant['valid_until'],'Derived phase lifetime differs')
    bound_document(grant['frozen_sample']);bound_document(grant['source_specification'])
    root=authority_root(approval['delegated_work_package']) if approval.get('delegated_work_package') else None
    if grant.get('renewal'):
        proof=bound_document(grant['renewal'])
        require(proof.get('project_sha256')==digest(p),'Purpose renewal belongs to another project grant')
    for phase in data['phases'].values():
        other=phase['approval'].get('delegated_work_package')
        if other and bound_document(other).get('work_package_id')==grant['work_package_id']:
            require(authority_root(other)==root,'Cannot reset purpose authority')
    return grant


def validate_attempt(data,approval,profile,workload,proposal,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    require(digest(profile) in grant['permitted_profile_sha256'],'Unapproved purpose profile')
    bucket=approval['budget_class'];require(bucket in grant['purpose_ceilings'],'Unknown research purpose')
    if grant.get('existing_purpose_suballocation'):
        validate_existing_purpose_suballocation(data,grant,proposed_seconds=proposal['walltime_seconds']*proposal.get('gpus',1))
    require(timestamp(now)+proposal['walltime_seconds']<=timestamp(grant['valid_until']),'Allocation exceeds purpose expiry')
    units=[u for u in workload['units'] if u['unit_id'] in proposal['unit_ids']]
    require(len(units)==1,'One exact logical workload per allocation')
    u=units[0];uid=u['unit_id'];require(grant['frozen_units'].get(uid)==frozen_retry_key(u) and grant['unit_purposes'].get(uid)==bucket,'Frozen purpose workload changed')
    used=0;unit_used=0;attempts=0;open_workers=0;requested=0;unit_requested=0
    for key,e in data['entries'].items():
        if e['state']=='released':continue
        a=data['phases'][data['entry_phases'][key]]['approval'];other=a.get('delegated_work_package')
        if not other or bound_document(other).get('work_package_id')!=grant['work_package_id']:continue
        cost=e['actual_gpu_seconds'] if e['state']=='settled' else e['reserved_gpu_seconds']
        request_cost=(e['proposal']['walltime_seconds']*e['proposal'].get('gpus',1)
                      if grant.get('maximum_requested_gpu_seconds_by_purpose') else 0)
        if a['budget_class']==bucket:
            used+=cost;requested+=request_cost
        if uid in e['proposal']['unit_ids']:
            unit_used+=cost;attempts+=1;unit_requested+=request_cost
        if e['state']!='settled':open_workers+=1
    require(used+proposal['walltime_seconds']<=grant['purpose_ceilings'][bucket],'Research purpose budget exceeded')
    require(unit_used+proposal['walltime_seconds']<=grant['unit_gpu_ceilings'][uid],'Logical workload resource ceiling exceeded')
    if grant.get('maximum_requested_gpu_seconds_by_purpose'):
        require(requested+proposal['walltime_seconds']<=grant['maximum_requested_gpu_seconds_by_purpose'][bucket],
                'Purpose cumulative requested duration exceeded')
        require(unit_requested+proposal['walltime_seconds']<=grant['unit_requested_gpu_ceilings'][uid],
                'Logical workload cumulative requested duration exceeded')
    segment_limits = grant.get('planned_training_seconds', {})
    if uid in segment_limits:
        limits = segment_limits[uid]
        envelope = bound_document(grant['resource_envelope'])
        require(grant['maximum_attempts']==1 and envelope.get('planned_training_seconds')==segment_limits
                and not grant.get('existing_purpose_suballocation') and u['training_steps']>0
                and len(limits)>attempts and all(type(x) is int and x>0 for x in limits)
                and proposal['walltime_seconds']==limits[attempts] and proposal['retry_of']==[]
                and bool(proposal.get('planned_continuation')) == (attempts>0),
                'Unapproved training segment or repeated attempt')
    else:
        require(attempts<grant['maximum_attempts'],'Research purpose attempt ceiling exhausted')
    require(open_workers<grant['maximum_workers'],'Research purpose worker ceiling exceeded')
