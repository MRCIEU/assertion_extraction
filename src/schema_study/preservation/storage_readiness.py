"""Storage estimates and fail-closed wave preflight; never a quota/resource ledger."""
from schema_study.execution.site_paths import SITE_USER
from datetime import datetime, timezone
import math
import subprocess
from schema_study.preservation.checkpoint_retention import bound, identity, require

MIB=1024**2


def measured_size(receipt, condition, fallback):
    if receipt is None:
        return dict(fallback, measured=False, provenance='architecture components + explicit serializer allowances; replace after WPF0')
    required={'condition_id','model_revision','configuration_sha256','environment_sha256','checkpoint_manifest_sha256',
              'final_model_bytes','resume_checkpoint_bytes','peak_temporary_bytes','file_count','allocated_bytes','measured'}
    require(required<=set(receipt) and receipt['measured'] is True, 'Incomplete measured storage receipt')
    require(receipt['condition_id']==condition['condition_id'] and receipt['model_revision']==condition['model_revision'], 'Storage measurement condition mismatch')
    for key in ['configuration_sha256','environment_sha256']:
        require(condition.get(key) is not None and receipt[key]==condition[key], 'Storage measurement configuration/environment binding absent or mismatched')
    require(len(receipt['checkpoint_manifest_sha256'])==64 and all(c in '0123456789abcdef' for c in receipt['checkpoint_manifest_sha256']), 'Checkpoint measurement manifest hash invalid')
    for k in ['final_model_bytes','resume_checkpoint_bytes','peak_temporary_bytes','file_count','allocated_bytes']:
        require(type(receipt[k]) is int and receipt[k]>0, 'Invalid measured storage size')
    require(receipt['resume_checkpoint_bytes']>=receipt['final_model_bytes'], 'Resume omits required state')
    return receipt


def scenarios(matrix, counts, prior_storage, *, record_bytes=65536, semantic_bytes_per_request=24576,
              failed_slots=2, concurrency=2, measurements=None, measurement_bindings=None, prediction_evidence=None):
    """Incremental future bytes, excluding existing assets already in quota usage.

    Per-record numbers are planning allowances, not measured sizes or scientific
    truncation limits. Failures beyond the reserved slots block another wave.
    """
    require(len(matrix)>0 and 0<concurrency<=len(matrix), 'Invalid matrix/concurrency')
    require(record_bytes>0 and semantic_bytes_per_request>0 and failed_slots>=0, 'Invalid planning allowance')
    require({c['group'] for c in matrix}=={'A','B','C'}, 'Complete three-group matrix required')
    old={x['condition_id']:x for x in prior_storage['conditions']};sizes=[]
    for c in matrix:
        if c['group']=='A':continue
        params=old[c['condition_id']]['trainable_parameters_estimate']
        # Eight-bit optimiser footprints are not yet measured: budget two FP32
        # moments conservatively, plus serialization/RNG/cursor receipts.
        extra=16*MIB if c['group']=='B' else 64*MIB
        fallback=dict(final_model_bytes=params*4+2*MIB,resume_checkpoint_bytes=params*12+extra,
                      peak_temporary_bytes=params*12+extra,file_count=12,allocated_bytes=params*12+extra)
        expected={**c,**(measurement_bindings or {}).get(c['condition_id'],{})}
        s=measured_size((measurements or {}).get(c['condition_id']),expected,fallback)
        sizes.append(dict(condition_id=c['condition_id'],group=c['group'],**s,
                          all_intermediate_count=old[c['condition_id']]['retained_checkpoints']))
    formal_requests=sum(counts['biored/test']+counts['bc8/bc8'] for c in matrix)
    dev_requests=sum(counts['biored/dev'] for c in matrix if c['group']!='A')
    total_requests=formal_requests+dev_requests
    # Raw outputs, offset/hash indexes, semantic/localisation/decomposition/
    # certainty/NLI records all retained. The latter allowance is unresolved
    # until their actual output multiplicity is measured.
    predictions=total_requests*record_bytes
    semantics=total_requests*semantic_bytes_per_request
    indexes=total_requests*256
    logs_metrics_manifests=2*1024**3
    permanent_models=sum(s['final_model_bytes'] for s in sizes)
    permanent=permanent_models+predictions+semantics+indexes+logs_metrics_manifests
    shard_files=sum(2*math.ceil(counts[split]/1000)+4 for c in matrix
                    for split in (['biored/test','bc8/bc8']+(['biored/dev'] if c['group']!='A' else [])))
    max_examples=max(counts['biored/test'],counts['bc8/bc8'],counts['biored/dev'])
    max_resume=max(s['resume_checkpoint_bytes'] for s in sizes);max_final=max(s['final_model_bytes'] for s in sizes)
    # Latest + previous + distinct C best, then one new publication. Failed
    # interrupted checkpoints are separate explicit slots, never auto-deleted.
    active_steady=3*max_resume*concurrency
    publication=max_resume*concurrency
    failures=max_resume*failed_slots
    final_export=max_final*concurrency
    raw_wave=max_examples*record_bytes*concurrency
    failed_raw=max_examples*record_bytes*failed_slots
    pack_publication=raw_wave # source raw records coexist with accepted pack
    rolling_peak=permanent+active_steady+publication+failures+final_export+raw_wave+failed_raw+pack_publication
    all_resumes=sum(s['resume_checkpoint_bytes']*s['all_intermediate_count'] for s in sizes)
    result=[]
    for name,working,durable in [('A',permanent+all_resumes+publication+failures+raw_wave+failed_raw+pack_publication,0),
                                  ('B',rolling_peak,0),
                                  ('C',rolling_peak+max_resume+2*MIB,permanent+2*sum(s['resume_checkpoint_bytes'] for s in sizes))]:
        rdsf_temporary=max_resume+2*MIB if name=='C' else 0
        result.append(dict(scenario=name,permanent_scientific_bytes=permanent,
            permanent_checkpoint_state_bytes=all_resumes if name=='A' else 0,
            active_training_steady_bytes=active_steady,concurrency=concurrency,
            temporary_checkpoint_publication_bytes=publication,final_export_overlap_bytes=final_export,
            prediction_pack_publication_bytes=pack_publication,active_raw_prediction_bytes=raw_wave,
            failed_interrupted_checkpoint_bytes=failures,failed_raw_prediction_bytes=failed_raw,
            RDSF_verification_staging_bytes=rdsf_temporary,
            peak_incremental_working_bytes=working,planning_margin_fraction=.2,
            planning_margin_bytes=math.ceil(working*.2),required_working_bytes=math.ceil(working*1.2),
            RDSF_bytes=durable,RDSF_temporary_publication_bytes=rdsf_temporary,
            RDSF_margin_bytes=math.ceil((durable+rdsf_temporary)*.2),required_RDSF_bytes=math.ceil((durable+rdsf_temporary)*1.2),
            estimated_peak_new_files=shard_files+5000+(concurrency+failed_slots)*(max_examples+100)
                +(sum(s['all_intermediate_count']*s['file_count'] for s in sizes) if name=='A'
                  else (4*concurrency+failed_slots)*max(s['file_count'] for s in sizes)),
            estimated_permanent_prediction_files=shard_files,
            per_request_unpacked_files=total_requests,
            policy='All checkpoints retained' if name=='A' else 'Active latest/previous/distinct best; independently accepted final export; checksum-verified packing',
            RDSF_policy='No durable preservation included; not disaster recovery' if name!='C' else 'Permanent outputs plus at most two verified periodic recovery generations per condition; no public base-model duplicates'))
    return dict(version='formal-storage-scenarios-v1',conditions=len(matrix),training_conditions=len(sizes),
        formal_requests=formal_requests,development_requests=dev_requests,total_prediction_records=total_requests,
        sizes=sizes,scenarios=result,components=dict(permanent_models=permanent_models,raw_predictions=predictions,
            semantic_localisation_decomposition_certainty_NLI=semantics,indexes=indexes,logs_metrics_statistics_manifests=logs_metrics_manifests),
        assumptions=dict(record_bytes=record_bytes,semantic_bytes_per_request=semantic_bytes_per_request,
            serializer='B 16 MiB/C 64 MiB per resume checkpoint; final metadata 2 MiB',
            optimizer='Conservative two FP32 moments for planning; not a measured NF4 optimiser footprint',
            failed_slots=failed_slots,records_per_shard=1000,semantic_multiplicity_measured=False,
            allowances_are_not_scientific_output_caps=True,all_new_checkpoint_sizes_measured=all(s['measured'] for s in sizes),
            base_assets_already_in_usage=True),prediction_size_evidence=prediction_evidence or [],
        production_policy_approved=False)


def preflight(quota, wave, envelope, *, now=None):
    """Wave is the aggregate of all admitted concurrency, not a new ledger.

    Caller binds outstanding storage liabilities from the existing production
    planner. No space is freed/reserved by this function.
    """
    now=now or datetime.now(timezone.utc); blockers=[]
    if quota.get('scope')!='user_work':blockers.append('USER_QUOTA_UNAVAILABLE')
    needed=['soft_bytes','used_bytes','in_doubt_bytes','soft_files','used_files','in_doubt_files']
    if any(type(quota.get(k)) is not int or quota[k]<0 for k in needed):blockers.append('QUOTA_COUNTERS_UNAVAILABLE')
    try:
        timestamp=datetime.fromisoformat(quota['captured_at'].replace('Z','+00:00'))
        if not 0<=(now-timestamp).total_seconds()<=300:blockers.append('QUOTA_SNAPSHOT_STALE')
    except (KeyError,ValueError,TypeError):blockers.append('QUOTA_TIMESTAMP_INVALID')
    require(all(type(wave.get(k)) is int and wave[k]>=0 for k in ['peak_bytes','temporary_bytes','files','existing_liabilities_bytes','existing_liabilities_files']), 'Invalid wave accounting')
    require(wave['peak_bytes']>=wave['temporary_bytes'], 'Temporary publication omitted from peak')
    if wave.get('training_conditions',0)>0 and (not wave.get('publication_included') or wave['temporary_bytes']==0):
        blockers.append('CHECKPOINT_PUBLICATION_HEADROOM_MISSING')
    required=math.ceil(wave['peak_bytes']*1.2)+wave['existing_liabilities_bytes']
    required_files=math.ceil(wave['files']*1.2)+wave['existing_liabilities_files']
    remaining=None;remaining_files=None
    if not any(x in blockers for x in ['USER_QUOTA_UNAVAILABLE','QUOTA_COUNTERS_UNAVAILABLE']):
        remaining=max(0,quota['soft_bytes']-quota['used_bytes']-quota['in_doubt_bytes'])
        remaining_files=max(0,quota['soft_files']-quota['used_files']-quota['in_doubt_files'])
        if required>remaining:blockers.append('INSUFFICIENT_USER_BYTES')
        if required_files>remaining_files:blockers.append('INSUFFICIENT_USER_FILE_QUOTA')
    if not envelope.get('approved'):blockers.append('STORAGE_POLICY_APPROVAL_REQUIRED')
    if not envelope.get('retention_and_packing_adopted'):blockers.append('RETENTION_AND_PREDICTION_PACKING_NOT_ADOPTED')
    if not envelope.get('checkpoint_readback_accepted'):blockers.append('FRESH_PROCESS_CHECKPOINT_READBACK_PENDING')
    if not envelope.get('measured_sizes') and not envelope.get('explicit_provisional_envelope_approved'):blockers.append('STORAGE_MEASUREMENTS_OR_EXPLICIT_ENVELOPE_REQUIRED')
    if envelope.get('approved'):
        if required>envelope.get('max_bytes',0) or required_files>envelope.get('max_files',0):blockers.append('APPROVED_STORAGE_ENVELOPE_EXCEEDED')
        if envelope.get('wave_sha256')!=identity(wave):blockers.append('APPROVED_WAVE_BINDING_MISMATCH')
    if wave.get('requires_RDSF') and not envelope.get('RDSF_quota_confirmed'):blockers.append('RDSF_PROJECT_QUOTA_UNCONFIRMED')
    if wave.get('failed_slots_exhausted'):blockers.append('FAILED_OUTPUT_RETENTION_SLOTS_EXHAUSTED')
    return dict(ready=not blockers,blockers=blockers,required_peak_bytes=required,
                required_temporary_headroom_bytes=math.ceil(wave['temporary_bytes']*1.2),
                actual_user_remaining_bytes=remaining,actual_user_remaining_files=remaining_files,
                required_new_files=required_files,filesystem_free_space_used_as_quota=False,
                silent_cleanup=False,quota_scope=quota.get('scope'),wave_sha256=identity(wave))


def safe_concurrent_capacity(quota, *, permanent_future_bytes, permanent_future_files,
                             per_training_peak_bytes, per_training_peak_files, maximum_conditions):
    """Physical planning bound only; never grants concurrency or storage."""
    require(per_training_peak_bytes>0 and per_training_peak_files>0, 'Positive per-condition envelope required')
    remaining=max(0,quota['soft_bytes']-quota['used_bytes']-quota['in_doubt_bytes']-math.ceil(permanent_future_bytes*1.2))
    remaining_files=max(0,quota['soft_files']-quota['used_files']-quota['in_doubt_files']-math.ceil(permanent_future_files*1.2))
    slots=min(remaining//math.ceil(per_training_peak_bytes*1.2),remaining_files//math.ceil(per_training_peak_files*1.2),maximum_conditions)
    return dict(storage_only_capacity=int(slots),authorised_training_capacity=0,
                conditional_on_provisional_sizes=True,also_requires_canonical_resource_concurrency=True)


def live_bp1_quota(expected):
    """Refresh counters at start; the approved user/fileset identity stays fixed."""
    require(expected.get('user')==SITE_USER and SITE_USER!='UNCONFIGURED' and expected.get('fileset')=='sata1-hpc-user-work', 'Unapproved quota identity')
    result=subprocess.run(['/usr/lpp/mmfs/bin/mmlsquota','-u',SITE_USER,'--block-size','1K','-Y',
        'mmfs1:sata1-hpc-user-work'],capture_output=True,text=True,timeout=20,check=True)
    rows=result.stdout.splitlines();require(len(rows)==2, 'Ambiguous quota response')
    row=dict(zip(rows[0].split(':')[6:],rows[1].split(':')[6:]))
    require(row['name']==expected['user'] and row['filesetname']==expected['fileset'] and row['quotaType']=='USR', 'Quota scope mismatch')
    return dict(scope='user_work',user=row['name'],fileset=row['filesetname'],
        captured_at=datetime.now(timezone.utc).isoformat(),soft_bytes=int(row['blockQuota'])*1024,
        used_bytes=int(row['blockUsage'])*1024,in_doubt_bytes=int(row['blockInDoubt'])*1024,
        soft_files=int(row['filesQuota']),used_files=int(row['filesUsage']),in_doubt_files=int(row['filesInDoubt']))


def require_runtime_storage(binding):
    require(isinstance(binding,dict), 'Approved storage binding is required before formal runtime')
    expected=bound(binding['quota_ref']);quota=live_bp1_quota(expected)
    wave=bound(binding['wave_ref']);envelope=bound(binding['envelope_ref'])
    result=preflight(quota,wave,envelope)
    require(result['ready'], 'Storage preflight denied: '+','.join(result['blockers']))
    return result
