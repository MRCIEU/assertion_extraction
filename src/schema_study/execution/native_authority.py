"""The approved native-schema package within ResourceLedger v2.1, not a new ledger."""
from schema_study.execution.resource_contract import digest, require, timestamp
from schema_study.execution.resource_project_amendment import effective_project
from schema_study.execution.resource_phases import frozen_retry_key

CEILINGS={'formal_native':648000,'qlora_validation':4500,'semantic_validation':2400}


def validate_authority(data,approval,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    project=effective_project(data)
    require(grant.get('state')=='approved' and grant.get('work_package_id')=='native-schema-study-20261204','Native authority absent')
    require(grant['ledger_path']==approval['ledger_path'] and grant['project_id']==approval['project_id'],'Native project differs')
    require(project['total_gpu_seconds']==grant['project_ceiling']==662472 and project['max_concurrency']==grant['max_concurrency']==6,'Native project bounds differ')
    require(grant['bucket_ceilings']==CEILINGS and grant['maximum_outstanding_gpu_seconds']==172800,'Native phase ceilings differ')
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])<=timestamp(project['valid_until']),'Native authority expired')
    require(timestamp(approval['valid_until'])<=timestamp(grant['valid_until']),'Phase expiry exceeds grant')
    source=bound_document(grant['confirmation']);require(source['approved'] is True,'Researcher approval absent')
    permission=bound_document(grant['resource_permission']);require(permission['account_eligible'] is True and permission['scheduler_gpu_limit']>=6,'Account capacity not permitted')
    require(grant['resource_envelope'] in project['work_package_resource_envelopes'],'Native envelope not recorded')
    for phase in data['phases'].values():
        ref=phase['approval'].get('delegated_work_package')
        if ref and bound_document(ref).get('work_package_id')==grant['work_package_id']:require(ref==approval['delegated_work_package'],'Native authority cannot reset')
    return grant


def validate_attempt(data,approval,profile,workload,proposal,grant,*,now):
    require(digest(profile) in grant['permitted_profile_sha256'],'Native profile differs')
    bucket=approval['budget_class'];require(bucket in CEILINGS,'Unknown native resource purpose')
    require(proposal['walltime_seconds']<=28800 and timestamp(now)+proposal['walltime_seconds']<=timestamp(grant['valid_until']),'Native allocation exceeds duration/expiry')
    units=[u for u in workload['units'] if u['unit_id'] in proposal['unit_ids']]
    require(units and all(frozen_retry_key(u)==grant['frozen_units'].get(u['unit_id']) for u in units),'Frozen native work changed')
    require(all(grant['unit_buckets'][u['unit_id']]==bucket for u in units),'Work moved between resource purposes')
    if bucket=='formal_native':require(all(c['entity']=='E2' and c['predicate']=='P3' for u in units for c in u['conditions']),'Only native formal conditions approved')
    consumed=0;attempts={u['unit_id']:0 for u in units}
    for key,entry in data['entries'].items():
        if entry['state']=='released':continue
        phase=data['phases'][data['entry_phases'][key]]
        if phase['approval'].get('delegated_work_package')!=approval['delegated_work_package']:continue
        if phase['approval'].get('budget_class')==bucket:consumed+=entry['actual_gpu_seconds'] if entry['state']=='settled' else entry['reserved_gpu_seconds']
        for uid in set(entry['proposal']['unit_ids']) & set(attempts):attempts[uid]+=1
    require(consumed+proposal['walltime_seconds']<=CEILINGS[bucket],'Native purpose envelope exceeded')
    require(all(attempts[u]<grant['unit_attempt_limits'][u] for u in attempts),'Explicit native attempt limit exhausted')
