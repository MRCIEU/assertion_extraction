"""Append-only project grants; the original v2.1 migration grant is immutable."""
from schema_study.execution.resource_contract import digest, require, timestamp
from schema_study.execution.resource_phases import validate_project


def effective_project(data):
    project=data['project_approval']
    for record in data.get('project_amendments',[]):
        amendment=record['amendment'];new=record['project']
        require(amendment['previous_project_sha256']==digest(project)
                and amendment['new_project_sha256']==digest(new),'Project amendment chain differs')
        require(amendment.get('state')=='approved' and amendment.get('authority') and amendment.get('statement'),
                'Explicit project amendment required')
        require(new['project_id']==project['project_id'] and new['ledger_path']==project['ledger_path'],
                'Amendment cannot change project/ledger')
        project=new
    return project


def project_at_authority(data, project_sha256):
    """Retain a purpose's original limits across an append-only budget increase.

    This never expands the purpose grant. Current project checks still apply;
    only an unchanged policy with an additive budget/envelope can follow it.
    """
    current = effective_project(data)
    if digest(current) == project_sha256:
        return current
    projects = [data['project_approval']] + [r['project'] for r in data.get('project_amendments', [])]
    matches = [i for i, p in enumerate(projects) if digest(p) == project_sha256]
    require(len(matches) == 1, 'Purpose project anchor missing or ambiguous')
    index = matches[0]
    allowed = {'total_gpu_seconds', 'work_package_resource_envelopes', 'approval_id', 'authority', 'statement'}
    for i in range(index, len(projects) - 1):
        before, after = projects[i:i + 2]
        record = data['project_amendments'][i]
        require(record['amendment'].get('additive_budget_only') is True,
                'Purpose cannot inherit an unrelated project amendment')
        require({k:v for k,v in before.items() if k not in allowed} ==
                {k:v for k,v in after.items() if k not in allowed}, 'Purpose operating policy changed')
        require(after['total_gpu_seconds'] >= before['total_gpu_seconds'], 'Purpose project ceiling decreased')
        old = before.get('work_package_resource_envelopes', [])
        require(after.get('work_package_resource_envelopes', [])[:len(old)] == old,
                'Prior purpose envelope removed')
    return projects[index]


def validate_amendment(amendment,project,previous,approval,*,now):
    require(amendment.get('version')=='resource-project-amendment-v1' and amendment.get('state')=='approved'
            and amendment.get('authority') and amendment.get('statement'),'Explicit project amendment approval required')
    require(timestamp(amendment['valid_from'])<=timestamp(now)<timestamp(amendment['valid_until']),'Project amendment expired')
    require(amendment['previous_project_sha256']==digest(previous) and amendment['new_project_sha256']==digest(project),
            'Project amendment identity differs')
    require(amendment['ledger_path']==approval['ledger_path'],'Wrong amendment ledger')
    validate_project(project,approval,now=now)


def validate_live_operating_limits(amendment, project, previous):
    """Keep active reservations valid during an explicitly approved monotone limit change."""
    from schema_study.execution.work_package_authority import bound_document
    limits=('maximum_single_allocation_seconds','maximum_outstanding_gpu_seconds')
    allowed=set(limits)|{'approval_id','authority','statement','permitted_profile_sha256'}
    require({k:v for k,v in project.items() if k not in allowed}
            =={k:v for k,v in previous.items() if k not in allowed},
            'Live operating amendment cannot change budgets, concurrency, expiry or envelopes')
    confirmation=bound_document(amendment.get('confirmation'))
    require(confirmation.get('approved') is True,'Operating-limit confirmation absent')
    require(any(project.get(k)!=previous.get(k) for k in limits),'No operating limit change')
    for key in limits:
        value=project.get(key)
        require(type(value) is int and 0<previous[key]<=value<=project['total_gpu_seconds']
                and confirmation.get(key)==value,'Live operating limit must be explicitly approved and nondecreasing')
    require(project[limits[0]]<=project[limits[1]],'Individual limit exceeds outstanding limit')
    require(set(previous.get('permitted_profile_sha256',[]))<=set(project.get('permitted_profile_sha256',[])),
            'Live amendment cannot remove an active resource profile')


def validate_live_budget_extension(amendment, project, previous):
    """Append explicitly approved purpose capacity without changing active allocations."""
    from schema_study.execution.work_package_authority import bound_document
    allowed={'total_gpu_seconds','work_package_resource_envelopes','approval_id','authority','statement'}
    require({k:v for k,v in project.items() if k not in allowed}=={k:v for k,v in previous.items() if k not in allowed},
            'Live budget extension cannot change concurrency, expiry, profiles or operating limits')
    confirmation=bound_document(amendment.get('confirmation'))
    require(confirmation.get('approved') is True and type(project['total_gpu_seconds']) is int
            and project['total_gpu_seconds']>previous['total_gpu_seconds']
            and confirmation.get('total_gpu_seconds')==project['total_gpu_seconds'],
            'Exact explicit cumulative budget increase required')
    old=previous.get('work_package_resource_envelopes',[]);new=project.get('work_package_resource_envelopes',[])
    require(new[:len(old)]==old and len(new)==len(old)+1,'Exactly one additional purpose envelope required')
    require(confirmation.get('additional_resource_envelope')==new[-1],'New purpose not explicitly confirmed')
    envelope=bound_document(new[-1]);require(envelope.get('state')=='approved'
            and type(envelope.get('maximum_additional_gpu_seconds')) is int
            and envelope['maximum_additional_gpu_seconds']>0,'Invalid added purpose envelope')


def validate_temporary_concurrency(data, project, previous, *, now):
    """Scoped additive grant that remains readable by immutable older runtimes."""
    from schema_study.execution.work_package_authority import bound_document
    grant=project.get('temporary_concurrency',{})
    require('temporary_concurrency' not in previous,'Cannot replace an existing temporary concurrency grant')
    require({k:v for k,v in project.items() if k!='temporary_concurrency'}==previous,'Temporary grant cannot change existing project fields')
    require(previous['max_concurrency']==2 and grant.get('limit')==3,'Only scoped two-to-three concurrency amendment supported')
    require(grant.get('state')=='approved' and grant.get('authority'),'Explicit temporary concurrency authority absent')
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])<=timestamp(previous['valid_until']),'Temporary authority expired')
    confirmation=bound_document(grant['confirmation']);permission=bound_document(grant['permission'])
    require(confirmation.get('approved') is True and confirmation.get('temporary_concurrency')==3,'Researcher concurrency approval absent')
    require(permission.get('eligible') is True and permission.get('max_concurrent_allocations',0)>=3,'Permitted shared capacity absent')
    ids=grant.get('execution_ids',[])
    require(len(ids)==len(set(ids))==3,'Exactly three immutable executions required')
    known={x['execution_id']:p['approval'] for p in data['phases'].values() for x in p['approval'].get('execution_attempts',[])}
    require(set(ids)<=set(known),'Unknown scoped execution')
    require(all(known[k].get('production_purpose')=='bounded_readiness' for k in ids),'Temporary grant only covers bounded model validation')
    require({k for k,e in data['entries'].items() if e['state'] in {'reserved','submitting','pending','running','accounting_wait'}}<=set(scoped_validation_executions(data,grant)),'Unrelated active allocations prohibit live amendment')
    return grant


def scoped_validation_executions(data, grant):
    """A delegated second attempt inherits only its original logical allocation slot."""
    roots={k:k for k in grant['execution_ids']}
    known={x['execution_id']:p['approval'] for p in data['phases'].values() for x in p['approval'].get('execution_attempts',[])}
    for key,approval in known.items():
        recovery=approval.get('delegated_recovery',{})
        root=recovery.get('previous_execution_id')
        if root not in grant['execution_ids'] or not recovery.get('corrective_action'):continue
        old=known[root];entry=data['entries'].get(root,{})
        attempt=next(x for x in approval['execution_attempts'] if x['execution_id']==key)
        if (attempt['retry_of']==[root] and entry.get('state')=='settled'
            and approval.get('production_purpose')=='bounded_readiness'
            and approval.get('delegated_work_package')==old.get('delegated_work_package')
            and approval.get('delegated_workload')==old.get('delegated_workload')):
            from schema_study.execution.work_package_authority import bound_document
            bound_document(recovery['evidence'])
            roots[key]=root
    active=[roots[k] for k,e in data['entries'].items() if k in roots and e['state'] in {'reserved','submitting','pending','running','accounting_wait'}]
    require(len(active)==len(set(active)),'Duplicate active recovery for one validation workload')
    return roots


def reservation_concurrency_limit(data, proposal, *, now):
    project=effective_project(data);base=project['max_concurrency'];grant=project.get('temporary_concurrency')
    if not grant:return base
    roots=scoped_validation_executions(data,grant)
    if proposal['execution_id'] not in roots:return base
    require(not any(k!=proposal['execution_id'] and roots.get(k)==roots[proposal['execution_id']] and e['state'] in {'reserved','submitting','pending','running','accounting_wait'} for k,e in data['entries'].items()),'Logical validation slot already occupied')
    previous={k:v for k,v in project.items() if k!='temporary_concurrency'}
    validate_temporary_concurrency(data,project,previous,now=now)
    return grant['limit']
