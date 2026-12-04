"""Pure v2.1 contracts. ResourceLedger remains the only controller and writer."""
from schema_study.execution.resource_contract import digest, require, timestamp, validate_approval, validate_profile


def validate_project(grant, approval, *, now=None):
    require(grant.get('version') == 'resource-project-approval-v1' and grant.get('state') == 'approved', 'Explicit project approval required')
    for k in ('approval_id','authority','statement'):
        require(isinstance(grant.get(k),str) and grant[k].strip(), 'Missing project authority')
    require(grant.get('project_id') == approval['project_id'] and grant.get('ledger_path') == approval['ledger_path'], 'Project grant identity differs')
    require(type(grant.get('total_gpu_seconds')) is int and grant['total_gpu_seconds'] > 0, 'Independent project ceiling required')
    require(type(grant.get('max_concurrency')) is int and 1<=grant['max_concurrency']<=6, 'Unsupported project concurrency')
    require(timestamp(grant['valid_until']) > timestamp(grant['valid_from']), 'Invalid project grant lifetime')
    if now is not None:
        require(timestamp(grant['valid_from']) <= timestamp(now) < timestamp(grant['valid_until']), 'Project approval expired or inactive')
    return digest(grant)


def bundle(approval, profile, workload):
    validate_approval(approval, executable=False); validate_profile(approval,profile)
    require(digest(workload) == approval['matrix_sha256'], 'Phase workload differs')
    payload={'approval':approval,'profile':profile,'workload':workload}
    return {**payload,'sha256':digest(payload)}


def validate_phase(data, approval, profile, workload, *, now):
    from schema_study.execution.resource_project_amendment import effective_project
    project=effective_project(data)
    validate_project(project,approval,now=now)
    validate_approval(approval,now=now)
    phase=bundle(approval,profile,workload)
    require(approval.get('project_approval_sha256') == digest(project), 'New phase not bound to project grant')
    require(approval.get('phase_authorisation') == 'explicit_new_execution_phase', 'Explicit new phase approval absent')
    require(approval['max_concurrency']<=project['max_concurrency'],'Phase concurrency exceeds project')
    if 'permitted_profile_sha256' in project:
        from schema_study.execution.work_package_authority import delegated_profile_permitted
        require(approval['scheduler']['profile_sha256'] in project['permitted_profile_sha256']
                or delegated_profile_permitted(data,approval,profile,now=now),'Profile outside project amendment')
    if approval.get('delegated_work_package'):
        from schema_study.execution.work_package_authority import validate_authority
        validate_authority(data,approval,now=now)
    old=next(iter(data['phases'].values()))
    require(approval['scheduler']['cluster'] == old['approval']['scheduler']['cluster']
            and profile.get('user') == old['profile'].get('user'), 'Unsupported accounting cluster/user change')
    attempts=approval.get('execution_attempts')
    require(isinstance(attempts,list) and attempts, 'Exact approved execution attempts required')
    require(len({x['attempt_id'] for x in attempts}) == len(attempts)
            and len({x['execution_id'] for x in attempts}) == len(attempts), 'Duplicate approved attempts')
    for x in attempts:
        require(set(x)=={'attempt_id','execution_id','retry_of'} and isinstance(x['attempt_id'],str) and x['attempt_id']
                and isinstance(x['retry_of'],list) and len(set(x['retry_of']))==len(x['retry_of']), 'Invalid attempt approval')
        require(isinstance(x['execution_id'],str) and len(x['execution_id'])==64, 'Unbound attempt digest')
    return phase


def scientific_key(unit):
    """A phase/code rebinding alone cannot erase an accepted scientific output.

    Adapter, model, tokens, environment and decoding remain part of identity.
    Changed scientific inputs require distinct units, never an alias of old work.
    """
    identity={k:v for k,v in unit['identity'].items() if k!='repository_commit'}
    return digest({'kind':unit['kind'],'identity':identity,'items':unit['items'],
                   'training_steps':unit.get('training_steps',0)})


def frozen_retry_key(unit):
    """Explicit environment repair only; exact frozen token items and science remain."""
    from schema_study.execution.resource_contract import COUNTERS, PER_ITEM
    identity={k:v for k,v in unit['identity'].items() if k not in ('repository_commit','environment','tokenizer')}
    return digest({'kind':unit['kind'],'identity':identity,'items':unit['items'],
                   'conditions':unit['conditions'],**{k:unit[k] for k in COUNTERS+PER_ITEM}})
