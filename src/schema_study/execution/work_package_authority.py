"""Bounded delegated attempts; exact phase records still use the canonical ledger."""
from schema_study.execution.site_paths import SITE_ACCOUNT
import hashlib
import json
import re
from pathlib import Path
from schema_study.execution.resource_contract import digest, require, timestamp, utc_now
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.resource_project_amendment import effective_project


def bound_document(ref):
    path = Path(ref['path'])
    require(path.is_absolute() and path.is_file(), 'Delegation evidence absent')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'Delegation evidence changed')
    return json.loads(raw)


def validate_authority(data, approval, *, now):
    ref = approval.get('delegated_work_package')
    if ref is None:
        return None
    grant = bound_document(ref)
    if grant.get('version') == 'bounded-research-purpose-authority-v1':
        from schema_study.execution.research_purpose_authority import validate_authority as check
        return check(data,approval,grant,now=now)
    if grant.get('version') == 'native-study-authority-v1':
        from schema_study.execution.native_authority import validate_authority as check
        return check(data,approval,grant,now=now)
    if grant.get('version') == 'wpf0c-delegated-authority-v1':
        from schema_study.execution.encoder_validation_contract import validate_authority as check
        return check(data,approval,grant,now=now)
    if grant.get('version') == 'wpf0-delegated-authority-v1':
        from schema_study.execution.model_validation_contract import validate_authority as check
        return check(data, approval, grant, now=now)
    if grant.get('version') == 'wp2a-delegated-authority-v1':
        return validate_profiling_authority(data,approval,grant,now=now)
    project = effective_project(data)
    require(grant.get('version') == 'bounded-work-package-authority-v1'
            and grant.get('state') == 'approved' and grant.get('authority'), 'Explicit work-package authority required')
    require(grant.get('work_package_id') and approval.get('delegated_workload') in ('inference', 'lora'), 'Invalid delegated workload')
    source = grant['source']; path = Path(source['path'])
    require(path.is_absolute() and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == source['sha256'], 'Researcher authority source changed')
    require(grant['project_id'] == approval['project_id'] and grant['ledger_path'] == approval['ledger_path'], 'Delegated project differs')
    require(grant['project_ceiling'] == project['total_gpu_seconds']
            and grant['max_concurrency'] == project['max_concurrency'], 'Delegation cannot expand project envelope')
    require(timestamp(grant['valid_from']) <= timestamp(now) < timestamp(grant['valid_until'])
            <= timestamp(project['valid_until']), 'Work-package authority inactive or expired')
    require(timestamp(approval['valid_until']) <= timestamp(grant['valid_until']), 'Derived phase exceeds work-package lifetime')
    require(grant['maximum_new_attempts_per_workload'] == 2, 'Unsupported delegated attempt limit')
    require(grant.get('scientific_configuration_changes') is False and grant.get('model_checkpoint_changes') is False,
            'Scientific changes are outside delegation')
    require(all(grant.get(k) is False for k in ('quantisation', 'truncation', 'offload', 'multi_gpu')), 'Unsupported scientific fallback')
    baseline = grant['baseline_execution_ids']
    require(len(baseline) == len(set(baseline)) and set(baseline) <= set(data['entries']), 'Invalid delegation baseline')
    require(all(data['entries'][key]['state'] == 'settled' for key in baseline)
            and sum(data['entries'][key]['actual_gpu_seconds'] for key in baseline) == grant['historical_gpu_seconds'],
            'Historical accounting differs from delegation')
    for phase in data['phases'].values():
        previous = phase['approval'].get('delegated_work_package')
        if previous:
            other = bound_document(previous)
            if other['work_package_id'] == grant['work_package_id']:
                require(previous == ref, 'Cannot reset or replace work-package authority')
    require(grant['institutional_permission']['confirmed'] is True
            and grant['institutional_permission'].get('evidence'), 'Institutional permission absent')
    return grant


def delegated_profile_permitted(data, approval, profile, *, now):
    """Only walltime can differ from an already permitted resource profile."""
    grant = validate_authority(data, approval, now=now)
    if grant and grant.get('version') in ('native-study-authority-v1','bounded-research-purpose-authority-v1'):
        return digest(profile) in grant['permitted_profile_sha256']
    if grant and grant.get('version')=='wpf0c-delegated-authority-v1':
        from schema_study.execution.validation_recovery import reduced_profile_permitted
        return reduced_profile_permitted(data,approval,profile,grant)
    if grant and grant.get('version') in ('wp2a-delegated-authority-v1','wpf0-delegated-authority-v1','wpf0c-delegated-authority-v1'):
        return digest(profile) in grant['permitted_profile_sha256']
    if not grant or 'walltime_adjustment_within_project_envelope' not in grant['allowed_actions']:
        return False
    allowed = effective_project(data).get('permitted_profile_sha256', [])
    def without_walltime(value):
        if isinstance(value, dict):
            return {k: without_walltime(v) for k, v in value.items() if k != 'walltime_seconds'}
        if isinstance(value, list):
            return [without_walltime(v) for v in value]
        return value
    return any(digest(p['profile']) in allowed and without_walltime(profile) == without_walltime(p['profile'])
               for p in data['phases'].values())


def validate_derived_attempt(data, approval, profile, workload, proposal, *, now=None):
    grant = validate_authority(data, approval, now=now or utc_now())
    if grant is None:
        return
    if grant.get('version') == 'bounded-research-purpose-authority-v1':
        from schema_study.execution.research_purpose_authority import validate_attempt
        return validate_attempt(data,approval,profile,workload,proposal,grant,now=now or utc_now())
    if grant.get('version') == 'native-study-authority-v1':
        from schema_study.execution.native_authority import validate_attempt
        return validate_attempt(data,approval,profile,workload,proposal,grant,now=now or utc_now())
    if grant.get('version') == 'wpf0c-delegated-authority-v1':
        from schema_study.execution.encoder_validation_contract import validate_attempt
        return validate_attempt(data,approval,profile,workload,proposal,grant,now=now or utc_now())
    if grant.get('version') == 'wpf0-delegated-authority-v1':
        from schema_study.execution.model_validation_contract import validate_attempt
        return validate_attempt(data,approval,profile,workload,proposal,grant,now=now or utc_now())
    if grant.get('version') == 'wp2a-delegated-authority-v1':
        return validate_profiling_attempt(data,approval,profile,workload,proposal,grant,now=now or utc_now())
    name = approval['delegated_workload']; scope = grant['institutional_scope']
    units = [u for u in workload['units'] if u['unit_id'] in proposal['unit_ids']]
    require(len(units) == 1 and frozen_retry_key(units[0]) == grant['scientific_frozen_keys'][name],
            'Delegated scientific inputs or objective changed')
    require(units[0]['kind'] == ('inference' if name == 'inference' else 'training'), 'Delegated workload kind changed')
    mode = 'inference_smoke' if name == 'inference' else 'lora_smoke'
    resource = profile['compatible_resources_by_mode'][mode][proposal['gpu_profile']]
    require(all(resource[k] == scope[k] for k in ('account', 'partition', 'qos'))
            and resource['gres'] in scope[name+'_gres'] and resource['gpus'] == 1, 'Resource outside institutional scope')
    require(resource['walltime_seconds'] == proposal['walltime_seconds']
            and resource['min_gpu_memory_mib'] >= scope['minimum_memory_mib'][name], 'Delegated resource bound changed')
    require(timestamp(now or utc_now()) + proposal['walltime_seconds'] <= timestamp(grant['valid_until']),
            'Allocation exceeds work-package lifetime')
    capacity = bound_document(proposal['capacity_selection']['evidence'])
    proof = capacity.get(proposal['gpu_profile'], {})
    require(proof.get('eligible') is True and proof.get('historically_observed_memory_mib', 0) >= resource['min_gpu_memory_mib']
            and proof.get('runtime_memory_gate_retained') is True, 'Allocated device capacity not established')
    observed = bound_document(proof['existing_diagnostic'])
    devices = observed.get('devices', [])
    require(observed.get('device_count') == 1 and len(devices) == 1
            and devices[0]['memory_mib'] >= resource['min_gpu_memory_mib']
            and re.search(resource['gpu_name_pattern'], devices[0]['name'], re.IGNORECASE)
            and devices[0]['bf16_supported'] is True,
            'Capacity evidence does not describe a compatible allocated device')
    prior = []
    for key, entry in data['entries'].items():
        if entry['state'] == 'released':
            continue
        phase = data['phases'][data['entry_phases'][key]]
        selected = [u for u in phase['workload']['units'] if u['unit_id'] in entry['proposal']['unit_ids']]
        if any(frozen_retry_key(u) == grant['scientific_frozen_keys'][name] for u in selected):
            prior.append(key)
            require(not any(u['unit_id'] in data['receipts'] for u in selected), 'Accepted scientific output cannot be rerun')
    new = set(prior) - set(grant['baseline_execution_ids'])
    require(len(new) < grant['maximum_new_attempts_per_workload'], 'Work-package attempt limit exhausted')
    require(set(proposal['retry_of']) == set(prior), 'Derived retry must retain every previous attempt')
    if new:
        recovery = approval.get('delegated_recovery', {})
        require(recovery.get('previous_execution_id') in new and recovery.get('corrective_action')
                and recovery.get('failure_class') in ('technical', 'resource', 'environment'), 'Corrective recovery evidence required')
        bound_document(recovery['evidence'])
        require(all(data['entries'][key]['state'] == 'settled' and data['entries'][key].get('accounting', {}).get('state')
                    in {'FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'CANCELLED', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE'}
                    for key in new), 'Recover only after failed terminal accounting')


def validate_profiling_authority(data,approval,grant,*,now):
    project=effective_project(data)
    require(grant['state']=='approved' and grant['work_package_id']=='WP2A' and grant['authority'],'WP2A authority absent')
    require(grant['ledger_path']==approval['ledger_path'] and grant['project_id']==approval['project_id'],'WP2A project differs')
    require(grant['project_ceiling']==project['total_gpu_seconds']==21600 and project['max_concurrency']==2,'WP2A project envelope differs')
    require(grant['maximum_additional_gpu_seconds']==14400 and grant['maximum_attempts_per_logical_workload']==2,'WP2A bounds differ')
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])
            <=timestamp(project['valid_until']) and timestamp(approval['valid_until'])<=timestamp(grant['valid_until']),'WP2A expiry differs')
    source=grant['specification'];path=Path(source['path'])
    require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256'],'WP2A specification changed')
    require(grant['institutional_permission_confirmed'] is True,'WP2A institutional permission absent')
    envelope=bound_document(grant['resource_envelope'])
    require(envelope['state']=='approved' and envelope['maximum_additional_gpu_seconds']==14400
            and grant['resource_envelope'] in project['work_package_resource_envelopes'],'WP2A envelope not recorded in canonical project')
    for phase in data['phases'].values():
        ref=phase['approval'].get('delegated_work_package')
        if ref and bound_document(ref).get('work_package_id')=='WP2A':
            require(ref==approval['delegated_work_package'],'WP2A authority cannot be replaced')
    return grant


def validate_profiling_attempt(data,approval,profile,workload,proposal,grant,*,now):
    require(digest(profile) in grant['permitted_profile_sha256'],'WP2A profile unapproved')
    resource=profile['compatible_resources_by_mode']['inference'][proposal['gpu_profile']]
    require(all(resource[k]==v for k,v in {'account':SITE_ACCOUNT,'partition':'gpu','qos':'normal',
        'gres':'gpu:rtx_3090:1','gpus':1,'cpus':4,'memory_mib':32768,'min_gpu_memory_mib':23000}.items()),'WP2A resources differ')
    require(resource['walltime_seconds']==proposal['walltime_seconds'],'WP2A walltime differs')
    require(timestamp(now)+proposal['walltime_seconds']<=timestamp(grant['valid_until']),'WP2A allocation exceeds validity')
    selected=[u for u in workload['units'] if u['unit_id'] in proposal['unit_ids']]
    require(selected and all(frozen_retry_key(u)==grant['frozen_units'].get(u['unit_id']) for u in selected),'WP2A frozen work changed')
    require({k:v for k,v in proposal['identity'].items() if k!='repository_commit'}==grant['scientific_identity'],'WP2A scientific environment changed')
    logical=proposal.get('logical_workloads',[])
    expected=sorted({grant['unit_logical_workloads'][u['unit_id']] for u in selected})
    require(sorted(logical)==expected and len(logical)==len(set(logical)),'WP2A logical workload differs')
    require(proposal['input_tokens']<=grant['maximum_input_tokens'] and proposal['output_tokens']<=grant['maximum_output_tokens'],
            'WP2A token envelope exceeded')
    consumed=0;attempts={key:0 for key in logical}
    for key,entry in data['entries'].items():
        phase=data['phases'][data['entry_phases'][key]]
        ref=phase['approval'].get('delegated_work_package')
        if not ref or ref!=approval['delegated_work_package'] or entry['state']=='released':continue
        consumed+=entry['actual_gpu_seconds'] if entry['state']=='settled' else entry['reserved_gpu_seconds']
        for name in set(entry['proposal'].get('logical_workloads',[])) & set(logical):attempts[name]+=1
    require(consumed+proposal['gpus']*proposal['walltime_seconds']<=14400,'WP2A aggregate GPU envelope exceeded')
    require(all(v<2 for v in attempts.values()),'WP2A logical attempt limit exhausted')
    if any(attempts.values()):
        recovery=approval.get('delegated_recovery',{})
        require(recovery.get('corrective_action') and recovery.get('evidence'),'WP2A corrective evidence required')
        bound_document(recovery['evidence'])
        previous=data['entries'].get(recovery.get('previous_execution_id'),{})
        require(previous.get('state')=='settled' and previous.get('accounting',{}).get('state') in {'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED','PREEMPTED','BOOT_FAIL','DEADLINE'},
                'WP2A recovery requires failed terminal accounting')

# Frozen callers retain these names; the implementation is shared.
validate_wp2a_authority = validate_profiling_authority
validate_wp2a_attempt = validate_profiling_attempt
