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


def validate_amendment(amendment,project,previous,approval,*,now):
    require(amendment.get('version')=='resource-project-amendment-v1' and amendment.get('state')=='approved'
            and amendment.get('authority') and amendment.get('statement'),'Explicit project amendment approval required')
    require(timestamp(amendment['valid_from'])<=timestamp(now)<timestamp(amendment['valid_until']),'Project amendment expired')
    require(amendment['previous_project_sha256']==digest(previous) and amendment['new_project_sha256']==digest(project),
            'Project amendment identity differs')
    require(amendment['ledger_path']==approval['ledger_path'],'Wrong amendment ledger')
    validate_project(project,approval,now=now)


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
    require({k for k,e in data['entries'].items() if e['state'] in {'reserved','submitting','pending','running','accounting_wait'}}<=set(ids),'Unrelated active allocations prohibit live amendment')
    return grant


def reservation_concurrency_limit(data, proposal, *, now):
    project=effective_project(data);base=project['max_concurrency'];grant=project.get('temporary_concurrency')
    if not grant or proposal['execution_id'] not in grant['execution_ids']:return base
    previous={k:v for k,v in project.items() if k!='temporary_concurrency'}
    validate_temporary_concurrency(data,project,previous,now=now)
    return grant['limit']
