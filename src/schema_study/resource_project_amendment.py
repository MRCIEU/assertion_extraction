"""Append-only project grants; the original v2.1 migration grant is immutable."""
from schema_study.resource_contract import digest,require,timestamp
from schema_study.resource_phases import validate_project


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
