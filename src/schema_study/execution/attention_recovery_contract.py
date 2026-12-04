"""Explicit one-allocation E5-only recovery, preserving the original grant."""
import copy
from schema_study.execution.resource_contract import digest,require,timestamp
from schema_study.execution.work_package_authority import bound_document
from schema_study.execution.attention_memory import POLICY
from schema_study.execution.checkpoint_input_storage import POLICY as STORAGE_POLICY


def subset_workload(original,commit):
    require(len(original['units'])==2,'Original QLoRA panel differs')
    result=copy.deepcopy(original);unit=result['units'][1]
    require(unit['conditions']==[{'dataset':'biored','split':'train','setting':'sft_train','entity':'E5','predicate':'P3'}],'Wrong recovery condition')
    require(unit['training_steps']==3 and unit['training_examples']==48 and unit['requests']==0,'Original E5 workload differs')
    unit['identity']['repository_commit']=commit;result['units']=[unit];result['conditions']=unit['conditions']
    return result


def validate_extension(approval,grant,proposal,workload,prior,*,now):
    extension=bound_document(approval['attention_recovery_extension'])
    storage=extension.get('version')=='e5-cpu-storage-recovery-authority-v1'
    limit=5 if storage else 4
    require(extension.get('version') in ('e5-attention-recovery-authority-v1','e5-cpu-storage-recovery-authority-v1') and extension.get('state')=='approved' and extension.get('authority'),'Explicit E5 recovery approval missing')
    require(extension['parent_authority']==approval['delegated_work_package'] and extension['ledger_path']==grant['ledger_path'] and extension['project_id']==grant['project_id'],'Cannot replace original authority or ledger')
    require(extension['project_ceiling']==grant['project_ceiling']==21600 and extension['package_ceiling']==grant['maximum_additional_gpu_seconds']==10800,'Budget changed')
    require(extension['valid_until']==grant['valid_until'] and timestamp(extension['valid_from'])<=timestamp(now)<timestamp(extension['valid_until']),'Recovery expiry changed')
    require(extension['selected_case_indices']==[1] and extension['attention_policy']==POLICY and extension['maximum_new_gpu_seconds']==3600 and extension['maximum_attempts_for_B']==limit,'Recovery scope expanded')
    confirmation=bound_document(extension['confirmation']);request=bound_document(extension['approved_proposal'])
    require(confirmation.get('approved') is True and confirmation.get('statement') and confirmation.get('condition')=='E5/P3' and confirmation.get('maximum_gpu_seconds')==3600 and confirmation.get('unchanged')==['cumulative_budget','scientific_inputs','acceptance_criteria','expiry'],'Explicit scoped researcher confirmation differs')
    if storage:
        require(extension.get('activation_policy')==confirmation.get('activation_policy')==STORAGE_POLICY,'CPU storage approval missing')
        resource=request['recommendation']['candidate_resources']
        require(resource['maximum_gpu_seconds']==3600 and resource['gres']=='gpu:rtx_3090:1' and resource['cpus']==4 and resource['host_memory_gib']==32 and request['accounting_unchanged']['expiry']==grant['valid_until'],'Approved CPU storage proposal differs')
        previous=bound_document(extension['previous_manifest'])
        require(previous['execution_id'] in prior and previous.get('selected_case_indices')==[1] and previous.get('attention_policy')==POLICY and not previous.get('activation_policy'),'Wrong failed attention predecessor')
        previous_approval=bound_document(previous['readiness_refs']['approval'])
        require(previous_approval['delegated_work_package']==approval['delegated_work_package'],'Previous authority changed')
    else:
        require(not extension.get('activation_policy'),'Historical attention approval cannot enable CPU storage')
        require(request['resources']['maximum_gpu_seconds']==3600 and request['resources']['gres']=='gpu:rtx_3090:1' and request['expiry']==grant['valid_until'],'Approved proposal differs')
    original=bound_document(extension['original_manifest']);refs={k:bound_document(v) for k,v in original['readiness_refs'].items()}
    require(refs['approval']['delegated_work_package']==approval['delegated_work_package'] and original['role']=='B','Wrong original workload authority')
    require(approval['delegated_workload']=='B' and len(prior)==limit-1 and set(proposal['retry_of'])==set(prior) and original['execution_id'] in prior,'Exactly one explicitly scoped additional B allocation permitted')
    require(workload==subset_workload(refs['workload'],proposal['identity']['repository_commit']),'Changed E5 frozen workload')
    require(proposal['walltime_seconds']==3600 and proposal['gpus']==1 and proposal['requests']==0 and proposal['training_steps']==3 and proposal['training_examples']==48,'Recovery workload/resource bound differs')
    require(proposal['unit_ids']==[workload['units'][0]['unit_id']],'Unselected workload in recovery')
    return limit


def validate_plan(plan,refs):
    require(plan.get('selected_case_indices')==[1] and plan.get('attention_policy')==POLICY and plan['role']=='B','Only E5 FP32 attention recovery permitted')
    extension=bound_document(refs['approval']['attention_recovery_extension']);original=bound_document(extension['original_manifest'])
    storage=extension.get('version')=='e5-cpu-storage-recovery-authority-v1'
    require(plan.get('activation_policy')==(STORAGE_POLICY if storage else None),'Unapproved activation storage policy')
    if storage:require(extension.get('activation_policy')==STORAGE_POLICY,'Missing CPU storage authority')
    require(plan['readiness_refs']['panel']==original['readiness_refs']['panel'] and plan['panel_sha256']==original['panel_sha256'],'Original frozen panel changed')
    require(refs['panel']['cases'][1]['condition']['granularity']=='E5/P3','E5 case index changed')
    work=bound_document(original['readiness_refs']['workload'])
    require(refs['workload']==subset_workload(work,plan['repository_commit']),'Recovery runtime workload differs')
    require(refs['proposal']['training_examples']==48 and refs['proposal']['training_steps']==3 and refs['proposal']['requests']==0,'Full recovery workload not counted')
    return True
