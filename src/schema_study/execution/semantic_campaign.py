"""Bounded central events for the paired-finding pilot. Call under the project event lock."""
from collections import Counter
from pathlib import Path
import json
import os
import tempfile
from schema_study.execution import semantic_handoff as bridge
from schema_study.execution.bp1_execution import digest as file_digest, file_checks
from schema_study.execution.resource_contract import require, digest, utc_now, timestamp
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.resource_project_amendment import effective_project
from schema_study.execution.runtime_binding import read_bound as read, integrate, submit
from schema_study.formal_axis_extension.events import dispatch, publish
from schema_study.semantics.semantic_evaluation import stable_hash

STAGES = tuple(bridge.REQUESTS)
LIMITS = ((48,32,600),(8,2048,1500),(32,256,1500),(48,2048,6600),(122,256,4200))


def link(p):
    path = Path(p)
    require(path.is_absolute() and path.resolve() == path and path.is_file(), 'Unsafe receipt')
    return dict(path=str(path),sha256=file_digest(path))


def store(p, obj):
    bridge.publish_once(p, obj)
    return link(p)


def confirmed(proof, request, now):
    pkg = read(request)
    require(pkg['protocol']=='paired-finding/1' and pkg['binding']=='semantic-task-v2'
            and pkg['requests']==258 and pkg['output_tokens']==155648
            and pkg['maximum_seconds']==14400 and pkg['previous']['sha256']==bridge.SUPERSEDED
            and tuple(tuple(pkg['contracts'][s]['limits']) for s in STAGES)==LIMITS,
            'Wrong campaign')
    require(proof['package']==request and all(proof[k] is True for k in
            ('approved','institution','resource_owner','researcher'))
            and proof['maximum_requested']==proof['maximum_consumed']==14400
            and proof['maximum_workers']==1 and proof['attempts']==1 and proof['allocations']==5
            and timestamp(proof['valid_from'])<=timestamp(now)<timestamp(proof['valid_until'])
            <=min(timestamp(pkg['expiry_no_later_than']),timestamp(proof['valid_from'])+30*86400),
            'Missing or expired campaign authority')


def history(data, request):
    rows=[]
    for key,ent in data['entries'].items():
        a=data['phases'][data['entry_phases'][key]]['approval']
        if not a.get('semantic_acceptance'):
            continue
        gate=read(a['semantic_acceptance'])
        if gate.get('package',{}).get('sha256')!=request['sha256']:
            continue
        require(gate['package']==request and ent['proposal']['execution_id']==key,
                'Foreign package reference')
        rows.append(dict(stage=gate['stage'],state=ent['state'],execution_id=key,
                         job=ent.get('job_id'),accounting=ent.get('accounting'),
                         requested=ent['reserved_gpu_seconds'],actual=ent.get('actual_gpu_seconds')))
    rows.sort(key=lambda r:STAGES.index(r['stage']))
    require(tuple(x['stage'] for x in rows)==STAGES[:len(rows)],'Non-contiguous history')
    for r,(_,_,cap) in zip(rows,LIMITS):
        require(r['requested']==cap and (r['actual'] is None or 0<=r['actual']<=cap),
                'Budget mismatch')
    return rows


def work(gate_ref, environment, resources, root):
    """Build only a fully determined unit. No placeholders for later judgements."""
    gate=read(gate_ref)
    pkg=read(gate['package'])
    parts=read(pkg['inputs'])
    stage=gate['stage']
    maximum,tokens,seconds=LIMITS[STAGES.index(stage)]
    rows=gate['items']
    require(gate['complete'] is True and 0<len(rows)<=maximum
            and (stage.endswith('judge') or len(rows)==maximum)
            and list((maximum,tokens,seconds))==pkg['contracts'][stage]['limits'],
            'Stage exceeds the reviewed scientific design')
    uid='paired-'+gate['package']['sha256'][:16]+'-'+stage
    conditions=list({digest(i['condition']):i['condition'] for i in rows}.values())
    schema='not_applicable_pair_semantics'
    decode=dict(temperature=0,max_new_tokens=tokens,enable_thinking=False)
    identity=dict(repository_commit=pkg['commit'],model=stable_hash(read(parts['model'])),
        adapter='none',tokenizer=stable_hash(read(parts['tokenizer'])['identity']),
        environment=stable_hash(read(environment)),entity_schema=schema,predicate_schema=schema,
        prompt=stable_hash(pkg['contracts'][stage]),dataset_version=gate['population'],
        backend='transformers',seed=13,decoding=stable_hash(decode))
    peak=max(x['input_tokens'] for x in rows)
    counters=dict(requests=len(rows),input_tokens=sum(x['input_tokens'] for x in rows),
        output_tokens=tokens*len(rows),training_steps=0,training_examples=0,target_tokens=0,
        max_input_tokens_per_request=peak,max_output_tokens_per_request=tokens,
        max_sequence_tokens=peak+tokens)
    unit=dict(unit_id=uid,kind='inference',identity=identity,conditions=conditions,
              depends_on=[],items=rows,**counters)
    workload=dict(units=[unit],conditions=conditions,semantic_acceptance=gate_ref)
    res=dict(resources,walltime_seconds=seconds)
    require(res['gres']=='gpu:rtx_3090:1' and res['gpus']==1 and res['min_gpu_memory_mib']>=23000
            and res['cpus']==4 and res['memory_mib']==32768,'Hardware mismatch')
    limits=dict(max_requests=len(rows),max_steps=0,max_examples=0,max_sequence_tokens=peak+tokens,
        max_new_tokens=tokens,max_total_input_tokens=counters['input_tokens'],
        max_total_output_tokens=counters['output_tokens'],micro_batch_size=1)
    return dict(uid=uid,seconds=seconds,schema=dict(schema_id=schema,predicate_source_sha256=schema),
        workload=workload,counters=counters,resources=res,decoding=decode,limits=limits,
        model=parts['model'],tokenizer=parts['tokenizer'],environment=environment,
        output=str(Path(root)/stage))


def build(root, gate_ref, proof_ref, base, profile_ref, previous):
    """Prepare a single additive purpose. All five share the same confirmation and history."""
    proof=read(proof_ref)
    gate=read(gate_ref)
    request=gate['package']
    confirmed(proof,request,utc_now())
    pkg=read(request)
    stage=gate['stage']
    unit_plan=work(gate_ref,base['manifests']['environment'],base['resources'],pkg['output_root'])
    uid,seconds=unit_plan['uid'],unit_plan['seconds']
    folder=root/'technical'/stage
    def save(name,value):
        return store(folder/(name+'.json'),value)
    workload=unit_plan['workload']
    u=workload['units'][0]
    identity=u['identity']
    profile=read(profile_ref)
    profile['compatible_resources_by_mode']={'inference':{uid:unit_plan['resources']}}
    scheduler={k:profile[k] for k in ('account','partition','cluster')}
    scheduler['profile_sha256']=digest(profile)
    q=dict(identity=identity,matrix_sha256=digest(workload),conditions=u['conditions'],
        unit_ids=[uid],depends_on=[],scheduler=scheduler,gpus=1,walltime_seconds=seconds,
        kind='inference',gpu_profile=uid,attempt_id=uid+'-once',retry_of=[],
        output_destination=unit_plan['output'],**unit_plan['counters'])
    q['execution_id']=digest(q)
    period={k:proof[k] for k in ('valid_from','valid_until')}
    require(timestamp(period['valid_until'])<=timestamp(previous['valid_until']),'Parent expiry')
    core=dict(authority=proof['authority'],statement=proof['statement'],state='approved')
    buckets={uid:seconds}
    env=save('envelope',dict(**core,confirmation=proof_ref,purpose_subceilings=buckets,
        maximum_additional_gpu_seconds=seconds,maximum_workers=1,maximum_attempts_per_logical_allocation=1))
    envelopes=previous['work_package_resource_envelopes']
    project=dict(previous,work_package_resource_envelopes=envelopes+[env])
    amendment=dict(**core,version='resource-project-amendment-v1',previous_project_sha256=digest(previous),
        new_project_sha256=digest(project),ledger_path=previous['ledger_path'],confirmation=proof_ref,**period)
    common=dict(project_id=project['project_id'],ledger_path=project['ledger_path'],**period)
    grant=save('purpose',dict(**common,version='bounded-research-purpose-authority-v1',state='approved',
        institutional_permission=True,work_package_id=uid,resource_envelope=env,confirmation=proof_ref,
        purpose_ceilings=buckets,maximum_requested_gpu_seconds_by_purpose=buckets,
        maximum_workers=1,maximum_attempts=1,frozen_sample=gate_ref,source_specification=request,
        permitted_profile_sha256=[digest(profile)],frozen_units={uid:frozen_retry_key(u)},
        unit_purposes={uid:uid},unit_gpu_ceilings=buckets,unit_requested_gpu_ceilings=buckets))
    approval=dict(**common,**core,version='resource-approval-v1',approval_id=uid,budget_id=uid,
        validity_scope='single paired finding stage',max_concurrency=1,max_gpus=1,
        automatic_retry=False,automatic_requeue=False,output_root=pkg['output_root'],
        total_gpu_seconds=seconds,max_walltime_seconds=seconds,limits=unit_plan['counters'],
        identities=[identity],conditions=u['conditions'],matrix_sha256=digest(workload),scheduler=scheduler,
        project_approval_sha256=digest(project),phase_authorisation='explicit_new_execution_phase',
        execution_attempts=[{k:q[k] for k in ('attempt_id','execution_id','retry_of')}],
        delegated_work_package=grant,delegated_workload=uid,budget_class=uid,
        production_purpose='bounded_validation',workload_scope='paired_finding',
        researcher_confirmation=proof_ref,semantic_acceptance=gate_ref)
    task=dict(version=pkg['binding'],accepted=True,method='paired_finding',stage=stage,
        protocol=pkg['contracts'][stage],population_id=gate['population'],source_acceptance=gate_ref,
        rows=gate['requests'],schema=save('schema',unit_plan['schema']),resource_profile=save('profile',profile),
        resource_workload=save('workload',workload),resource_proposal=save('proposal',q),
        repository_commit=pkg['commit'],execution_authority=proof_ref)
    manifests={k:unit_plan[k] for k in ('model','tokenizer','environment')}
    manifests.update(approval=save('approval',approval),task=save('task',task))
    plan=dict(contract='bp1-execution/v1',mode='inference',executable=True,synthetic=False,
        repository=str(Path(request['path']).parents[1]/'repository'),repository_commit=pkg['commit'],
        git_executable=base['git_executable'],python=base['python'],resource_identity=identity,
        execution_id=q['execution_id'],reservation_id='rsrc-'+digest(project['project_id'])[:12]+'-'+q['execution_id'],
        expires_at=period['valid_until'],output_dir=unit_plan['output'],resources=unit_plan['resources'],
        gpu_profile=uid,limits=unit_plan['limits'],decoding=unit_plan['decoding'],
        prompt_version=identity['prompt'],manifests=manifests)
    return dict(manifest=save('manifest',plan),project=project,amendment=amendment,gate=gate_ref)


def accepted(root, request, rows, terminal):
    receipts={}
    for row in rows:
        stage=row['stage']
        base=root/'receipts'/request['sha256']/stage
        handle=base/'accepted.PRIVATE.json'
        if not handle.exists():
            continue
        ref=json.loads(handle.read_bytes())
        require(link(base/'stage.json')==ref, 'Foreign scientific receipt')
        result=read(ref)
        record=result['receipt']
        require(row['state']=='settled' and row['accounting']['state']=='COMPLETED'
                and record['execution_id']==row['execution_id'] and record['job_id']==row['job']
                and row['actual']==record['actual'] and record['requested']==row['requested']
                and record['accepted_by_owner'] is True and record['stage']==stage==result['stage']
                and result['package']==stable_hash(read(request)) and read(link(base/'allocation.PRIVATE.json'))==record
                and terminal(row['job'])==[row['job'],'COMPLETED','0:0'],'Ungrounded receipt')
        receipts[stage]=ref
    return receipts


def measurements(stage, result, pkg):
    raw=list(read(result['raw']).values())
    duration=sum(r['request_elapsed_seconds'] for r in raw)
    generated=sum(r['completion_tokens'] for r in raw)
    total=result['receipt']['actual']
    require(duration>0 and total+1>=duration and generated>0,'Inconsistent timing')
    # Treat all non-generation wall time as one startup allowance. Never invent a breakdown.
    peak=max(r['prompt_tokens'] for r in raw)
    if stage=='source':
        future=read(read(pkg['verified_inputs']['pilot_source'])['requests'])
        ratio=max(1,max(x['input_tokens'] for x in future)/peak)
    else:
        # No pilot inventories exist yet. Retain the measured maximum-to-mean stress.
        ratio=max(1,peak*len(raw)/sum(r['prompt_tokens'] for r in raw))
    return dict(requests=len(raw),generation_seconds=duration,generated=generated,
                input_stress_ratio=ratio,startup=max(0,total-duration),validation=0,persistence=0)


def assess(root, pkg, receipts, science, *, priority, authority, tests):
    controls={k:receipts[k] for k in STAGES[:3]}
    data={k:read(v) for k,v in controls.items()}
    inv=read(data['controls_source']['inventory'])
    panel=data['controls_judge']['assessment']
    usable=[inv['rows'][x['case']] for x in panel if x['usable']]
    items=[r for x in usable for r in x['records']]
    flags=Counter(f for x in panel for f in set(x['flags']))
    critical=('target_substitution','unmasked_alias','negation','qualification','condition',
              'antecedent_review','association_to_cause','strengthening','unresolved_reference',
              'specificity_mismatch','negation_or_polarity')
    clean=all(flags[f]<2 for f in critical)
    raws=[r for d in data.values() for r in read(d['raw']).values()]
    keys=[r['request_id'] for r in raws]
    panel_check=science.verify_panel(pkg)
    checks=dict(identity=bool(items) and all(r['identity'] for r in items),
        masking=bool(items) and all(r['masked'] for r in items),
        evidence=bool(items) and all(r['evidence_valid'] and r['evidence'] for r in items),
        both_completeness_levels=bool(usable) and all(x['N'] and x['R'] for x in usable),
        no_systematic_failure=clean,no_systematic_identity_or_qualifier_loss=clean,
        no_context_promotion=all(item.get('anchor') is None for x in usable
                                 for item in x['relation'].values()),
        no_truncation=all(x['finish_reason']=='eos' for x in raws),
        no_leakage=len(panel_check)==56,protocol=pkg['protocol']=='paired-finding/1',
        no_duplicate=len(keys)==len(set(keys)),tests=tests,priority=priority,authority=authority,
        receipt_integrity=all(d['receipt']['accepted_by_owner'] for d in data.values()))
    costs={k:measurements(k,data['controls_'+k],pkg) for k in ('source','judge')}
    folder=root/'scientific'
    proof=store(folder/'evidence.json',dict(**controls,measurements=costs,checks=checks,
        timing_note='Startup includes all non-generation overhead. Separate validation and persistence times unavailable.'))
    decision=store(folder/'decision.json',science.assess(pkg,proof))
    bridge.pilot_decision(pkg,decision,receipts=controls,replay=science.replay_for(proof))
    return decision


def render(summary):
    lines=['# Paired semantic pilot','',
        'The 48 reference-positive cases were balanced by detection stratum. '
        'These descriptive comparisons do not estimate population performance. '
        'Missing denominators remain unavailable. The automated judgements have not been human reviewed.',
        '', '## Detection and retention', '',
        '| Dataset | Schema | Positions | Detected | Supported generalisations | Supported specific relationships | Unsupported | Unassessable |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in summary['detection']:
        lines.append('| '+' | '.join(str(x) for x in row)+' |')
    for level,title in [('relation','Relationship'),('full','Full finding')]:
        lines.extend(['','## '+title+' completeness and coverage','',
          'Primary compares E2/P0 with E2/P3. Secondary compares E0/P3 with E2/P3. '
          'The tables include the fixed denominators, missingness and paired difference bounds.'])
        for ds,table in summary['statistics'][level].items():
            lines.extend(['','### '+ds,'','| Measure | Value |','|---|---:|'])
            def expand(path,v):
                if isinstance(v,dict):
                    for k,item in v.items():
                        expand(path+[str(k)],item)
                else:
                    lines.append('| '+' / '.join(path)+' | '+('unavailable' if v is None else str(v))+' |')
            expand([],table)
    lines.extend(['','## Resource use','','| Stage | Job | Requested seconds | Allocated seconds | Generation seconds | Generated tokens |',
                  '|---|---|---:|---:|---:|---:|'])
    for r in summary['allocations']:
        lines.append('| '+' | '.join(str(r[k]) for k in ('stage','job','requested','actual','generation_seconds','generated'))+' |')
    return '\n'.join(lines)+'\n'


def report(root, request, receipts, rows, science):
    pkg=read(request)
    cases=read(read(pkg['inputs'])['cases'])[8:]
    src=read(receipts['pilot_source'])
    result=read(receipts.get('pilot_judge',receipts['pilot_source']))
    require((not read(src['next_requests']))==src['skip_empty']==('pilot_judge' not in receipts)
            and len(receipts)==len(rows)==(4 if src['skip_empty'] else 5),'Missing stage')
    positions=read(result['positions'])
    cells=('E2/P0','E2/P3','E0/P3')
    require(len(positions)==144 and sum(r['status']=='positive' for r in positions)==61
            and {(c['candidate_id'],cell) for c in cases for cell in cells}==
                {(r['candidate'],r['condition']) for r in positions},'Unexpected pilot population')
    api=science.paired
    stats=api.report(cases,positions)
    require(stable_hash(stats)==stable_hash(result['assessment']),'Statistics changed')
    blind,key=api.blind_review(cases,read(src['inventory']),positions)
    require(len(blind)==len(key)==len({r['candidate'] for r in key})==12,'Incomplete review')
    if not src['skip_empty']:
        require(read(result['blinded'])==blind and read(result['key'])==key,'Changed blind material')
    folder=root/'analysis'
    counts=[]
    for ds in ('biored','bc8'):
        for cell in cells:
            subset=[r for r in positions if r['corpus']==ds and r['condition']==cell]
            tags=Counter(t for r in subset for t in r['tags'])
            counts.append([ds,cell,len(subset),sum(r['status']=='positive' for r in subset),
                *[tags[t] for t in ('supported_generalisation','supported_specific_relationship',
                                    'unsupported_relationship','unassessable')]])
    costs=[]
    for r in rows:
        raw=list(read(read(receipts[r['stage']])['raw']).values())
        costs.append(dict(stage=r['stage'],job=r['job'],requested=r['requested'],actual=r['actual'],
                          generation_seconds=sum(x['request_elapsed_seconds'] for x in raw),
                          generated=sum(x['completion_tokens'] for x in raw),requests=len(raw)))
    summary=dict(statistics=stats,detection=counts,allocations=costs,
        skip_empty=src['skip_empty'],reviewed_by_human=False,positions=result['positions'])
    refs=dict(summary=store(folder/'results.json',summary),blind=store(folder/'blind.json',blind),
              key=store(folder/'private-key.json',key))
    md=folder/'REPORT.PRIVATE.md'
    content=render(summary)
    if not md.exists():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as stream:
            stream.write(content.encode())
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(stream.name,md)
        finally:
            Path(stream.name).unlink()
    require(md.read_text()==content and len(read(refs['blind']))==12,'Changed report')
    return dict(**refs,report=link(md))


def reconcile(root, ledger, request, snapshot, terminal, science):
    """Run after scheduler accounting grace. Replay the owner proof for every completed row."""
    summary=ledger.reconcile(snapshot,now=utc_now())
    require(not summary['blocked'],'Accounting mismatch')
    with ledger._locked():
        data=ledger._load()
    rows=history(data,request)
    for row in rows:
        stage=row['stage']
        item=read(link(root/'technical'/stage/'binding.json'))
        manifest=item['manifest']
        require(read(manifest)['execution_id']==row['execution_id'],'Wrong allocation')
        if row['state']!='settled':
            return 'await_settlement',stage
        terminal_row=terminal(row['job'])
        store(root/'settlements'/(stage+'.json'),dict(row=row,terminal=terminal_row,manifest=manifest))
        if row['accounting']['state']!='COMPLETED':
            return 'hold_failure',stage
        gate=read(item['gate'])
        entry=data['entries'][row['execution_id']]
        record=bridge.owner_record(entry,manifest,terminal_row,item['gate'])
        directory=root/'receipts'/request['sha256']/stage
        if not (directory/'accepted.PRIVATE.json').exists():
            # The ledger already charged the job. Reconciliation is idempotent.
            return bridge.process_terminal(ledger,snapshot,manifest,terminal_row,item['gate'],
                now=utc_now(),directory=root/'receipts',process=science.processor(request),
                previous=gate.get('previous'))
        require(read(link(directory/'allocation.PRIVATE.json'))==record,'Changed owner evidence')
        # Replay every derived file from the sealed rows before trusting a release.
        require(science.processor(request)(record,gate.get('previous'),directory)==
                read(link(directory/'accepted.PRIVATE.json')),'Changed scientific receipt')
    return 'verified',None


def release(root, owner, request, proof_ref, gate_ref, base, profile_ref, *,
            receipts, science, pin, formal_remaining, idle, stopped):
    """Called only by the locked central event on a real accounting gap."""
    from schema_study.execution.resource_project_amendment import validate_amendment
    from schema_study.execution.resource_phases import validate_phase
    from schema_study.execution.work_package_authority import validate_derived_attempt
    now=utc_now()
    proof=read(proof_ref)
    confirmed(proof,request,now)
    gate=read(gate_ref)
    stage=gate['stage']
    require(gate['package']==request and not stopped() and idle(),'Formal work takes priority')
    events=root/'events'
    key='gpu-'+stage.replace('_','-')
    require(not (events/'intent'/key).exists(),'Do not resubmit a registered intent')
    with owner._locked():
        before=owner._load()
        previous_sha=file_digest(owner.path)
        state=owner._summary(before)
    require(not state['open_allocations'] and not state['blocked'],'No accounting gap')
    rows=history(before,request)
    require(bridge.next_event(rows,receipts)[1]==stage,'Stage not due')
    seconds=bridge.capacity(request,stage,rows,proof,now)
    current=effective_project(before)
    bridge.headroom(state,current,remaining_formal=formal_remaining,formal_ready=False,seconds=seconds)
    path=root/'technical'/stage/'binding.json'
    if not path.exists():
        store(path,build(root,gate_ref,proof_ref,base,profile_ref,current))
    item=read(link(path))
    require(item['gate']==gate_ref,'Stale stage')
    plan=read(item['manifest'])
    repo=Path(plan['repository'])
    require(repo==Path(request['path']).parents[1]/'repository' and repo.resolve()==repo,
            'Wrong execution checkout')
    binding=integrate(plan,file_checks(plan,repo))
    approval=binding.refs['approval']
    require(read(approval['delegated_work_package'])['confirmation']==proof_ref,
            'Changed researcher confirmation')
    amend=dict(item['amendment'],previous_ledger_sha256=previous_sha)
    target=item['project']
    if current!=target:
        validate_amendment(amend,target,current,owner.approval,now=now)
        envelope=read(approval['delegated_work_package'])['resource_envelope']
        require(target==dict(current,work_package_resource_envelopes=
                             current['work_package_resource_envelopes']+[envelope]),
                'Only the exact new purpose may be added')
        trial=dict(before,project_amendments=before['project_amendments']+[
            dict(project=target,amendment=amend)])
        validate_phase(trial,approval,binding.profile,binding.workload,now=now)
        validate_derived_attempt(trial,approval,binding.profile,binding.workload,binding.proposal,now=now)
        require(not stopped() and idle(),'Project priority changed')
        store(root/'technical'/stage/('amendment-'+previous_sha+'.json'),amend)
        owner.amend_project(amend,target)
    owner.register_phase(approval,binding.profile,binding.workload)
    replay=science.replay_for(read(gate['release'])['evidence']) if 'release' in gate else None
    actual=bridge.preflight(binding,gate_ref,now=utc_now(),remaining_formal=formal_remaining,
        formal_ready=not idle(),unresolved=stopped(),release_pin=pin,verify=science.verify_panel,
        replay=replay,receipts=receipts)
    require(actual==seconds and not stopped() and idle(),'New formal dependency')
    logs=root/'logs'/stage
    logs.mkdir(mode=0o700,parents=True,exist_ok=True)
    def send():
        require(not stopped(own=key) and idle(),'Unresolved intent')
        return submit(item['manifest']['path'],repo,logs)['job_id']
    jid=dispatch(events,key,item['manifest'],send)
    with owner._locked():
        entry=owner._load()['entries'][plan['execution_id']]
    require(jid.isdigit() and entry['job_id']==jid and entry['token']==plan['reservation_id']
            and entry['execution_manifest_sha256']==item['manifest']['sha256'],'Unconfirmed submission')
    return jid
