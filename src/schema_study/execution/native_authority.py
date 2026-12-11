"""The approved native-schema package within ResourceLedger v2.1, not a new ledger."""
from schema_study.execution.resource_contract import digest, require, timestamp, utc_now
from schema_study.execution.resource_project_amendment import effective_project
from schema_study.execution.resource_phases import frozen_retry_key

CEILINGS={'formal_native':648000,'qlora_validation':4500,'semantic_validation':2400}


def operating_limits(grant):
    return {'maximum_single_allocation_seconds':grant.get('maximum_single_allocation_seconds',28800),
            'maximum_outstanding_gpu_seconds':grant['maximum_outstanding_gpu_seconds']}


def require_recorded_limit_amendment(data, grant):
    """A longer allocation needs the canonical append-only amendment, not a new grant alone."""
    from schema_study.execution.work_package_authority import bound_document
    amendment=bound_document(grant.get('resource_limits_amendment'))
    records=[r for r in data.get('project_amendments',[]) if r['amendment']==amendment]
    require(len(records)==1,'Operating-limit amendment is not recorded in canonical ledger')
    project=records[0]['project'];confirmation=bound_document(amendment.get('confirmation'))
    require(amendment.get('state')=='approved' and confirmation.get('approved') is True,'Operating-limit approval absent')
    require(project['total_gpu_seconds']==662472 and project['max_concurrency']==6
            and project['valid_until']==grant['valid_until'],'Operating amendment changes scientific resource envelope')
    for key,value in operating_limits(grant).items():
        require(type(value) is int and value>0 and project.get(key)==value
                and confirmation.get(key)==value,'Operating limit lacks exact researcher confirmation')
    return amendment


def validate_attempt_limit_extension(parent, current):
    """An exhausted attempt limit needs an exact additional researcher approval."""
    from schema_study.execution.work_package_authority import bound_document
    old=parent['unit_attempt_limits'];new=current['unit_attempt_limits']
    changed={k:new.get(k) for k,v in old.items() if new.get(k)!=v}
    if not changed:return
    proof=bound_document(current.get('attempt_limit_confirmation'))
    require(proof.get('approved') is True and proof.get('parent_authority')==current.get('parent_authority')
            and proof.get('unit_attempt_limits')==changed,'Attempt extension lacks exact researcher approval')
    require(all(type(new[k]) is int and new[k]==old[k]+1 for k in changed),
            'Only one explicitly approved additional attempt per workload')


def validate_explicit_renewal(grant, project):
    """An explicit purpose renewal changes time, never historic purpose capacity."""
    from schema_study.execution.work_package_authority import bound_document
    renewal=bound_document(grant['expiry_renewal'])
    origin=grant;seen=set()
    for _ in range(16):
        marker=digest(origin['parent_authority']);require(marker not in seen,'Cyclic renewal ancestry');seen.add(marker)
        parent=bound_document(origin['parent_authority'])
        if parent.get('expiry_renewal')!=grant['expiry_renewal']:break
        require(parent['valid_until']==grant['valid_until'],'Inherited renewal expiry changed')
        origin=parent
    else:require(False,'Renewal ancestry too deep')
    require(renewal.get('approved') is True and renewal.get('institutional_permission') is True,
            'Explicit formal resource-owner permission required')
    require(renewal.get('parent_authority')==origin['parent_authority']
            and renewal.get('project_sha256')==digest(project), 'Renewal parent/project differs')
    require(renewal.get('previous_valid_until')==parent['valid_until']
            and renewal.get('valid_until')==grant['valid_until'], 'Renewal expiry differs')
    require(timestamp(parent['valid_until'])<timestamp(grant['valid_until'])<=timestamp(project['valid_until']),
            'Invalid explicit purpose renewal')
    require(renewal.get('project_ceiling')==project['total_gpu_seconds']==720000
            and renewal.get('max_concurrency')==project['max_concurrency']==6, 'Renewal project bounds differ')
    require(renewal.get('budget_class')=='formal_native' and renewal.get('bucket_ceilings')==parent['bucket_ceilings']==grant['bucket_ceilings']==CEILINGS,
            'Renewal cannot transfer purpose capacity')
    require(renewal.get('maximum_requested_gpu_seconds')==273600
            and renewal.get('maximum_single_allocation_seconds')==28800
            and renewal.get('maximum_first_wave_allocations')==5
            and isinstance(renewal.get('round_id'),str) and renewal['round_id'], 'Exact bounded continuation scope required')
    require(operating_limits(grant)['maximum_single_allocation_seconds']==28800
            and operating_limits(grant)['maximum_outstanding_gpu_seconds']<=172800,
            'Renewed round uses bounded eight-hour allocations')
    return renewal


def validate_source_renewal(data, approval, grant, *, now):
    """A separately renewed source purpose never inherits formal-purpose permission."""
    from schema_study.execution.work_package_authority import bound_document
    require(grant.get('source_validation_renewal') is not None, 'Separate source-purpose renewal required')
    proof = bound_document(grant['source_validation_renewal'])
    project = effective_project(data)
    require(proof.get('approved') is True and proof.get('institutional_permission') is True,
            'Explicit source-validation resource permission required')
    from schema_study.execution.resource_project_amendment import project_at_authority
    # Live project validity is checked below; the fixed source budget stays 1200.
    if proof.get('project_sha256') != digest(project):
        project_at_authority(data, proof.get('project_sha256'))
    require(proof.get('budget_class') == approval['budget_class'] == 'semantic_validation',
            'Source renewal purpose differs')
    require(proof.get('bucket_ceilings') == grant['bucket_ceilings'] == CEILINGS,
            'Source renewal cannot transfer capacity')
    require(proof.get('maximum_total_gpu_seconds') == 1200 and proof.get('maximum_concurrency') == 6,
            'Source renewal envelope differs')
    require(timestamp(proof['valid_from']) <= timestamp(now) < timestamp(proof['valid_until'])
            and timestamp(approval['valid_until']) <= timestamp(proof['valid_until']) <= timestamp(project['valid_until']),
            'Source-purpose renewal expired')
    require(approval.get('delegated_workload') in proof.get('unit_ids', []),
            'Workload outside four-request source renewal')
    return proof


def validate_round_requested(data, approval, proposal, grant, *, now=None):
    """Settling cheaply does not restore this round's submitted-duration allowance."""
    if approval.get('budget_class') == 'semantic_validation' and grant.get('expiry_renewal'):
        from schema_study.execution.work_package_authority import bound_document
        proof = validate_source_renewal(data, approval, grant, now=now or utc_now())
        consumed = 0
        for key, entry in data['entries'].items():
            phase = data['phases'][data['entry_phases'][key]]['approval']
            other = phase.get('delegated_work_package')
            if not other or bound_document(other).get('source_validation_renewal') != grant['source_validation_renewal']:
                continue
            if entry['state'] == 'settled': consumed += entry['actual_gpu_seconds']
            elif entry['state'] != 'released': consumed += entry['reserved_gpu_seconds']
        require(consumed + proposal['walltime_seconds'] * proposal.get('gpus', 1) <= proof['maximum_total_gpu_seconds'],
                'Source renewal cumulative attempt envelope exceeded')
        return
    if not grant.get('expiry_renewal'):return
    from schema_study.execution.work_package_authority import bound_document
    renewal=bound_document(grant['expiry_renewal'])
    require(approval['budget_class']=='formal_native','Renewal does not cover validation or semantic purposes')
    requested=0
    for key,entry in data['entries'].items():
        phase=data['phases'][data['entry_phases'][key]]['approval']
        if phase.get('budget_class','formal_native')!='formal_native':continue
        other=phase.get('delegated_work_package')
        if not other:continue
        prior=bound_document(other)
        if prior.get('expiry_renewal')!=grant['expiry_renewal']:continue
        # A reservation released before submission was never requested from Slurm.
        if entry['state']=='released' and not entry.get('job_id'):continue
        requested+=entry['proposal']['walltime_seconds']*entry['proposal'].get('gpus',1)
    require(requested+proposal['walltime_seconds']*proposal.get('gpus',1)<=renewal['maximum_requested_gpu_seconds'],
            'Cumulative requested duration for this round exceeded')


def validate_authority(data,approval,grant,*,now):
    from schema_study.execution.work_package_authority import bound_document
    project=effective_project(data)
    require(grant.get('state')=='approved' and grant.get('work_package_id')=='native-schema-study-20261204','Native authority absent')
    require(grant['ledger_path']==approval['ledger_path'] and grant['project_id']==approval['project_id'],'Native project differs')
    require(grant['project_ceiling']==662472 and project['total_gpu_seconds']>=grant['project_ceiling'] and project['max_concurrency']==grant['max_concurrency']==6,'Native project bounds differ')
    from schema_study.execution.resource_project_amendment import project_at_authority
    renewal_project = (project_at_authority(data, bound_document(grant['expiry_renewal'])['project_sha256'])
                       if grant.get('expiry_renewal') else project)
    renewal=validate_explicit_renewal(grant,renewal_project) if grant.get('expiry_renewal') else None
    if project['total_gpu_seconds']!=grant['project_ceiling']:
        records=data.get('project_amendments',[])
        require(any(x['project']['total_gpu_seconds']==grant['project_ceiling'] for x in records),'Original native envelope absent')
        require(renewal is not None or all(x['amendment'].get('additive_budget_only') is True for x in records if x['project']['total_gpu_seconds']>grant['project_ceiling']),'Native budget cannot inherit an unrelated resource expansion')
    require(grant['bucket_ceilings']==CEILINGS,'Native phase ceilings differ')
    limits=operating_limits(grant)
    require(0<limits['maximum_single_allocation_seconds']<=limits['maximum_outstanding_gpu_seconds']<=grant['project_ceiling'],
            'Invalid native operating limits')
    require(all(value<=project.get(key,{'maximum_single_allocation_seconds':28800,'maximum_outstanding_gpu_seconds':172800}[key])
                for key,value in limits.items()),'Operating limits exceed canonical project approval')
    if limits!={'maximum_single_allocation_seconds':28800,'maximum_outstanding_gpu_seconds':172800}:
        require_recorded_limit_amendment(data,grant)
    require(timestamp(grant['valid_from'])<=timestamp(now)<timestamp(grant['valid_until'])<=timestamp(project['valid_until']),'Native authority expired')
    require(timestamp(approval['valid_until'])<=timestamp(grant['valid_until']),'Phase expiry exceeds grant')
    if approval.get('budget_class') == 'semantic_validation' and renewal is not None:
        validate_source_renewal(data, approval, grant, now=now)
    source=bound_document(grant['confirmation']);require(source['approved'] is True,'Researcher approval absent')
    permission=bound_document(grant['resource_permission']);require(permission['account_eligible'] is True and permission['scheduler_gpu_limit']>=6,'Account capacity not permitted')
    require(grant['resource_envelope'] in project['work_package_resource_envelopes'],'Native envelope not recorded')
    ancestry=[approval['delegated_work_package']];current=grant
    for _ in range(16):
        parent_ref=current.get('parent_authority')
        if parent_ref is None:break
        require(parent_ref not in ancestry,'Cyclic continuation authority')
        parent=bound_document(parent_ref)
        for k in ('work_package_id','project_id','ledger_path','project_ceiling','max_concurrency','bucket_ceilings','resource_envelope'):
            require(current[k]==parent[k],'Continuation cannot expand or transfer authority')
        if current['valid_until']!=parent['valid_until']:
            validate_explicit_renewal(current,renewal_project)
        if operating_limits(current)!=operating_limits(parent):
            if current.get('expiry_renewal'):validate_explicit_renewal(current,renewal_project)
            else:require_recorded_limit_amendment(data,current)
        validate_attempt_limit_extension(parent,current)
        for k in ('frozen_units','unit_buckets'):
            require(all(current[k].get(x)==v for x,v in parent[k].items()),'Historical execution authority changed')
        ancestry.append(parent_ref);current=parent
    else:require(False,'Authority chain too deep')
    for phase in data['phases'].values():
        ref=phase['approval'].get('delegated_work_package')
        if ref and bound_document(ref).get('work_package_id')==grant['work_package_id']:require(ref in ancestry,'Native authority cannot reset or fork')
    return grant


def validate_attempt(data,approval,profile,workload,proposal,grant,*,now):
    validate_round_requested(data,approval,proposal,grant,now=now)
    require(digest(profile) in grant['permitted_profile_sha256'],'Native profile differs')
    bucket=approval['budget_class'];require(bucket in CEILINGS,'Unknown native resource purpose')
    require(proposal['walltime_seconds']<=grant.get('maximum_single_allocation_seconds',28800)
            and timestamp(now)+proposal['walltime_seconds']<=timestamp(grant['valid_until']),'Native allocation exceeds duration/expiry')
    units=[u for u in workload['units'] if u['unit_id'] in proposal['unit_ids']]
    require(units and all(frozen_retry_key(u)==grant['frozen_units'].get(u['unit_id']) for u in units),'Frozen native work changed')
    require(all(grant['unit_buckets'][u['unit_id']]==bucket for u in units),'Work moved between resource purposes')
    if bucket=='formal_native':require(all(c['entity']=='E2' and c['predicate']=='P3' for u in units for c in u['conditions']),'Only native formal conditions approved')
    consumed=0;attempts={u['unit_id']:0 for u in units}
    for key,entry in data['entries'].items():
        if entry['state']=='released':continue
        phase=data['phases'][data['entry_phases'][key]]
        from schema_study.execution.work_package_authority import bound_document
        other=phase['approval'].get('delegated_work_package')
        if other!=approval['delegated_work_package'] and (not other or bound_document(other).get('work_package_id')!=grant.get('work_package_id')):continue
        if phase['approval'].get('budget_class')==bucket:consumed+=entry['actual_gpu_seconds'] if entry['state']=='settled' else entry['reserved_gpu_seconds']
        for uid in set(entry['proposal']['unit_ids']) & set(attempts):attempts[uid]+=1
    require(consumed+proposal['walltime_seconds']<=CEILINGS[bucket],'Native purpose envelope exceeded')
    require(all(attempts[u]<grant['unit_attempt_limits'][u] for u in attempts),'Explicit native attempt limit exhausted')
