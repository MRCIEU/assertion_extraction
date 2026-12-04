"""Explicit, immutable third-attempt exception for two fixed validation workloads."""
import copy
from schema_study.execution.resource_contract import digest,require,timestamp
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.work_package_authority import bound_document


def validate_extension(approval,grant,proposal,workload,prior,*,now):
    extension=bound_document(approval['attempt_limit_extension'])
    require(extension.get('version')=='validation-attempt-extension-v1' and extension.get('state')=='approved'
            and extension.get('authority'),'Explicit attempt extension missing')
    require(extension['parent_authority']==approval['delegated_work_package'],'Attempt extension cannot replace original authority')
    require(extension['ledger_path']==grant['ledger_path'] and extension['project_id']==grant['project_id'],'Wrong extension project')
    require(extension['project_ceiling']==grant['project_ceiling']==21600
            and extension['package_ceiling']==grant['maximum_additional_gpu_seconds']==10800,'Extension changed budget')
    require(extension['valid_until']==grant['valid_until'] and timestamp(extension['valid_from'])<=timestamp(now)<timestamp(extension['valid_until']),'Extension changed or exceeded validity')
    require(extension['role_attempt_limits']=={'A':3,'B':3}
            and extension['role_maximum_gpu_seconds']=={'A':1200,'B':3600}
            and extension['maximum_new_gpu_seconds']==4800,'Extension scope expanded')
    confirmation=bound_document(extension['confirmation'])
    require(confirmation.get('approved') is True and confirmation.get('statement')
            and confirmation.get('role_attempt_limits')==extension['role_attempt_limits']
            and confirmation.get('role_maximum_gpu_seconds')==extension['role_maximum_gpu_seconds']
            and confirmation.get('unchanged')==['cumulative_budget','scientific_inputs','acceptance_criteria','expiry'],'Researcher extension confirmation differs')
    request=bound_document(extension['approved_request']);role=approval['delegated_workload']
    require(role in ('A','B') and len(prior)==2 and set(proposal['retry_of'])==set(prior),'Only a third attempt after both recorded predecessors is authorised')
    require(request['maximum_new_gpu_seconds']==4800 and request['expiry_unchanged']==grant['valid_until']
            and request['project_ceiling_unchanged']==21600 and request['validation_ceiling_unchanged']==10800
            and request['scientific_configuration_and_inputs_unchanged'] is True,'Approved request scope differs')
    requested=request['requests'][role]
    require(requested['original_grant']==approval['delegated_work_package']
            and requested['max_gpu_seconds']==proposal['walltime_seconds']==extension['role_maximum_gpu_seconds'][role],'Wrong original grant or allocation ceiling')
    original=bound_document(requested['proposal']);original_work=bound_document(requested['workload'])
    require({u['unit_id']:frozen_retry_key(u) for u in workload['units']}=={u['unit_id']:frozen_retry_key(u) for u in original_work['units']},'Extension changed exact frozen workload')
    expected=copy.deepcopy(original);expected['identity']['repository_commit']=proposal['identity']['repository_commit']
    expected['matrix_sha256']=digest(workload);expected.pop('execution_id');expected['execution_id']=digest(expected)
    require(proposal==expected,'Only source-commit rebinding of the fixed approved proposal is allowed')
    return 3
