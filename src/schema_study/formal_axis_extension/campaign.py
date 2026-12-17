"""Read-only campaign audit and non-executable ResourceLedger v2.1 proposal."""
import copy
import os
from pathlib import Path
import subprocess

from schema_study.execution.experiment_governance import (
    CANONICAL_LEDGER, atomic_json, read_bound, file_hash, submission_argv)
from schema_study.execution.resource_contract import (
    COUNTERS, PER_ITEM, digest, bind_workload, validate_profile, require, timestamp, utc_now)
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.resource_phases import frozen_retry_key, scientific_key
from schema_study.execution.resource_project_amendment import effective_project
from schema_study.execution.slurm_accounting import SlurmAccounting
from schema_study.formal_axis_extension.verify import IDS, REPO, policy, read, ref, templates


def limits(config):
    caps, training, units, purpose = {}, {}, {}, {}
    require(config==policy(), 'Scope changed')
    for cid, _, t, e in config['conditions']:
        caps[cid]=sum(t+e)*3600
        training[cid+'-train']=[h*3600 for h in t]
        units[cid+'-train']=sum(t)*3600
        for i,h in enumerate(e):
            units[cid+'-evaluate-%02d'%i]=h*3600
    purpose={k:k.split('-train')[0].split('-evaluate')[0] for k in units}
    require(sum(units.values())==sum(caps.values())==config['maximum_requested_gpu_seconds']
            ==config['maximum_additional_gpu_seconds']==1108800, 'Approval amount differs')
    require(max(max(t+e) for _,_,t,e in config['conditions'])*3600<=config['maximum_single_allocation_seconds']
            and config['maximum_workers']*config['maximum_single_allocation_seconds']
            ==config['maximum_outstanding_gpu_seconds']==237600,'Concurrent bound differs')
    return dict(purpose_ceilings=caps, maximum_requested_gpu_seconds_by_purpose=caps,
                planned_training_seconds=training, unit_gpu_ceilings=units,
                unit_requested_gpu_ceilings=units, unit_purposes=purpose)


def snapshot(root):
    previous=read(root/'predicate_axis_completion_20261213/PREPARED.PRIVATE.json')
    refs=previous['base_plan']['formal_refs']
    require(previous['canonical_ledger']==CANONICAL_LEDGER,'Wrong ledger path')
    ledger=ResourceLedger(CANONICAL_LEDGER,*[read_bound(refs[k]) for k in ('approval','profile','workload')])
    profile=ledger.profile
    require(profile['ledger_locking_verified'] and profile['ledger_locking']['protocol']=='posix-lockf-v1',
            'Unverified locking')
    require(all(os.access(path,os.X_OK) for path in profile['scheduler_executables'].values()),'Scheduler unavailable')
    require(file_hash(previous['site_binding']['path'])==previous['site_binding']['sha256'],'Site changed')
    live=SlurmAccounting(profile).snapshot(since=ledger.accounting_since(),user=profile['user'])
    with ledger._locked():
        data=ledger._load()
        summary=ledger._summary(data)
        state_hash=file_hash(ledger.path)
    project=effective_project(data)
    moments=utc_now()
    complete=summary['completed_gpu_seconds']
    require(complete+summary['outstanding_gpu_seconds']+summary['remaining_gpu_seconds']==project['total_gpu_seconds'],
            'Ledger arithmetic differs')
    matches=[]
    for key,entry in data['entries'].items():
        a=data['phases'][data['entry_phases'][key]]['approval']
        ids={s.get('condition_id') for s in a.get('formal_conditions',[])}
        if ids.intersection(IDS) or any(u.startswith(IDS) for u in entry['proposal']['unit_ids']):
            matches.append(dict(execution=key,state=entry['state'],job=entry['job_id']))
    return dict(ledger=CANONICAL_LEDGER,ledger_sha256=state_hash,project_sha256=digest(project),
                project_id=project['project_id'],as_of=moments,project_limit=project['total_gpu_seconds'],
                actual=complete,outstanding=summary['outstanding_gpu_seconds'],remaining=summary['remaining_gpu_seconds'],
                global_workers=project['max_concurrency'],global_outstanding_limit=project['maximum_outstanding_gpu_seconds'],
                global_single_limit=project['maximum_single_allocation_seconds'],active=summary['open_allocations'],
                blocked=bool(data['blocked']),expiry=project['valid_until'],
                expired=timestamp(moments)>=timestamp(project['valid_until']),matches=matches,
                active_gpu_jobs=sum(x['has_gpu'] for x in live['queue']),accounting_rows=len(live['accounting']),
                lock=profile['ledger_locking'],site=previous['site_binding']),profile


def workload(slot, plan, template, commit):
    cid=slot['condition_id']
    group=plan['condition']['group']
    encoder=group=='C'
    train=slot['operation']=='train'
    inv=plan['inventory']
    n=18725 if train else 0
    examples=n*(10 if encoder else 1)
    steps=1171*(10 if encoder else 1) if train else 0
    specs=slot['specs']
    counts={s['split']:s.get('partition',{}).get('expected_records',
            {'dev':6007,'test':6275,'bc8':26590}[s['split']]) for s in specs} if not train else {}
    req=sum(counts.values())+(60070 if encoder and train else 0)+(64 if encoder else 0)
    if encoder:
        bound=max(x['processed_tokens_with_window_overlap']['max'] for x in inv.values())
        inputs,targets,outputs,seq=(examples+req)*bound,0,0,512
    elif train:
        v=inv['biored/train']
        bound=v['input']['max']
        inputs,seq=v['input']['total'],v['sequence']['max']
        targets,outputs=v['sequence']['total']-inputs,0
    else:
        bound=max(v['input']['max'] for v in inv.values())
        inputs,targets,outputs,seq=req*bound,0,req*384,bound+384
    base_unit=read_bound(template['formal_refs']['workload'])['units'][0]
    identity=copy.deepcopy(base_unit['identity'])
    co=plan['condition']
    identity.update(repository_commit=commit,adapter='independent-'+cid,
                    entity_schema=digest([co['schema_id'],co['entity_level'],co['entity_labels']]),
                    predicate_schema=digest([co['schema_id'],co['predicate_level'],co['predicate_labels']]))
    splits=(['train','dev'] if encoder else ['train']) if train else list(counts)
    conditions=[dict(dataset='bc8' if s=='bc8' else 'biored',split=s,setting='sft_train' if train else 'sft_eval',
                     entity=co['entity_level'],predicate=co['predicate_level']) for s in splits]
    unit=dict(unit_id=slot['unit_id'],kind='training' if train else 'inference',identity=identity,
              conditions=conditions,depends_on=[],requests=req,input_tokens=inputs,output_tokens=outputs,
              target_tokens=targets,training_steps=steps,training_examples=examples,
              max_input_tokens_per_request=bound,max_output_tokens_per_request=384 if outputs else 0,max_sequence_tokens=seq,
              items=[dict(specs=specs,paired=slot.get('paired'),evaluation_counts=counts,
                          development_each_epoch=encoder and train,whole_training_schedule=train)])
    return dict(conditions=conditions,units=[unit])


def build(verification, out):
    config=policy()
    root=REPO.parent.parent
    require(out.resolve().parent==REPO.parent and not out.exists(),'Fresh private campaign directory required')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=REPO),'Dirty execution checkout')
    require(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()==config['branch'],
            'Unexpected execution branch')
    raw=read(verification)
    require(raw['synthetic'] is False and raw['execution_enabled'] is False and verification.is_absolute()
            and verification.resolve().parent==REPO.parent,'Expected private CPU evidence')
    for a,b in [(config['baseline'],raw['source_commit']),(raw['source_commit'],commit)]:
        subprocess.run(['git','merge-base','--is-ancestor',a,b],cwd=REPO,check=True)
    subprocess.run(['git','diff','--exit-code','--quiet',raw['source_commit'],commit,'--',
                    'configs/formal_axis_extension/scope.json','src/schema_study/formal_axis_extension/verify.py',
                    'src/schema_study/execution','src/schema_study/design','src/schema_study/extraction'],
                   cwd=REPO,check=True)
    subprocess.run(['bash','-n','scripts/slurm/experiment_runtime.sbatch'],cwd=REPO,check=True)
    require(raw['baseline']==config['baseline'] and raw['verifier']==ref(REPO/'src/schema_study/formal_axis_extension/verify.py')
            and set(raw['verified'])==set(IDS),'Wrong CPU evidence')
    registry=read_bound(raw['registry'])
    snap,profile=snapshot(root)
    require(not snap['matches'] and not snap['blocked'],'Review previous execution or accounting first')
    out.mkdir(mode=0o700)
    def save(path,value):
        atomic_json(out/path,value)
        return ref(out/path)
    profiles=copy.deepcopy(profile)
    modes={'inference':{},'lora':{}}
    profiles['compatible_resources_by_mode']=modes
    prior=templates(root)
    scope=limits(config)
    records, frozen, keys={}, {}, {}
    for cid in IDS:
        proof=raw['verified'][cid]
        require(proof['plan']==registry[cid]['plan'],'Input proof differs')
        plan=read_bound(proof['plan'])
        entries=[]
        for f in plan['slots']:
            slot=read_bound(f)
            mode=slot['operation']
            device=slot['resources']
            variant=cid+'-'+mode
            template=prior[plan['condition']['group']][mode]
            require(modes[template['mode']].setdefault(variant,device)==device,'Ambiguous profile')
            unit=workload(slot,plan,template,commit)
            u=unit['units'][0]
            uid=u['unit_id']
            require(frozen.setdefault(uid,frozen_retry_key(u))==frozen_retry_key(u),'Changed training unit')
            key=scientific_key(u)
            require(keys.setdefault(key,uid)==uid,'Overlapping scientific unit')
            q={k:u[k] for k in COUNTERS+PER_ITEM}
            q.update(identity=u['identity'],conditions=u['conditions'],depends_on=[],unit_ids=[uid],kind=u['kind'])
            bind_workload(dict(matrix_sha256=digest(unit)),q,unit)
            descriptor=f"{mode}-{slot['segment']:02d}"
            entries.append(dict(slot=f,workload=save(cid+'/'+descriptor+'.workload.PRIVATE.json',unit),
                                resource_mode=template['mode'],variant=variant,output=str(out/cid/'outputs'/descriptor),
                                duration=device['walltime_seconds'],requires_checkpoint=slot['requires_training_completion'],
                                requires_predecessor=slot['requires_partial_predecessor']))
        require(sum(x['duration'] for x in entries)==scope['purpose_ceilings'][cid],'Ceiling differs')
        records[cid]=dict(inputs=proof,segments=entries,training_status='awaiting_authority' if cid!=IDS[-1] else 'blocked_e3_review',
                          evaluation_status='awaiting_selected_checkpoint',accepted=False,submitted=False)
    require(set(frozen)==set(scope['unit_purposes']) and len(keys)==15,'Incorrect units')
    for cid,v in records.items():
        for a in v['segments']:
            s=read_bound(a['slot'])
            plan=dict(formal_contract='formal-governance-v2',executable=False,mode=a['resource_mode'],
                      gpu_profile=a['variant'],resources=s['resources'])
            a['syntax_only_argv']=submission_argv(plan,profiles,repository=REPO,
                manifest=out/cid/'NOT_RELEASED',logs=out/cid/'logs')
            argv=a['syntax_only_argv']
            argv[argv.index('--signal=B:USR1@60')]='--signal=B:USR1@900'
            argv.append(snap['site']['path'])
            require({'--test-only','--no-requeue','--export=NIL','--gres=gpu:rtx_3090:1',
                     '--time='+str(a['duration']//60)}<=set(argv) and Path(argv[-3]).is_file(),
                    'Unexpected scheduler arguments')
    scheduler={k:profiles[k] for k in ('cluster','account','partition')}
    scheduler['profile_sha256']=digest(profiles)
    validate_profile(dict(ledger_path=CANONICAL_LEDGER,scheduler=scheduler),profiles)
    handoff=root/'granularity_analysis_20261216/input_length_audit/entity_axis_readiness.json'
    review=dict(path=str(handoff),received=handoff.is_file(),hardware_acceptance=False,
                prior_e5_accepted_for_e3=False,extra_benchmark_authorised=False,
                separate_option=dict(seconds=1200,gpus=1,profile='rtx_3090',attempts=1,
                    training='isolated longest E3 full update and strict restoration',
                    evaluate='32 frozen development pairs on FP32 reference and document cache',
                    promotion=False,requires_separate_permission=True))
    if review['received']:
        review.update(handoff=ref(handoff),fields=list(read(handoff)),status='review_required')
    state=dict(commit=commit,branch=config['branch'],verification=ref(verification),snapshot=snap,conditions=records,
               execution_enabled=False,automatic_retry=False,submitted=[],settled=[],approval=None,
               evaluation_gates=dict(
                   B=['verified training selection and final readback',
                      'review proposed final receipt field patch before exported model release',
                      'no transfer of native batch-two evidence to other adapters',
                      'verify measured throughput fits each non-overlapping partition'],
                   C=['FP32 comparison at first development evaluation and selected checkpoint',
                      '32 paired rows per panel, rtol=atol=1e-5, identical decisions']),
               e3_review=review,priority=list(IDS),profile=save('profile.DISABLED.PRIVATE.json',profiles))
    manifest=save('CAMPAIGN.DISABLED.PRIVATE.json',state)
    sample=save('SAMPLE.PRIVATE.json',dict(verification=ref(verification),
                plans={k:v['inputs']['plan'] for k,v in records.items()},
                slots={k:[s['slot'] for s in v['segments']] for k,v in records.items()}))
    resources=dict(config,**scope,frozen_sample=sample,
                   version='bounded-research-purpose-authority-v1',resource_envelope=None,
                   amendment_required=dict(version='resource-project-amendment-v1',new_project_sha256=None,
                        state='proposal',authority=None,statement=None,confirmation=None,
                        open_allocations_permitted=False,retain_all_prior_envelopes=True),
                   frozen_units=frozen,permitted_profile_sha256=[digest(profiles)],
                   project_id=snap['project_id'],ledger_path=snap['ledger'],previous_ledger_sha256=snap['ledger_sha256'],
                   previous_project_sha256=snap['project_sha256'],preserved_project_balance=snap['remaining'],
                   proposed_project_ceiling=snap['project_limit']+config['maximum_additional_gpu_seconds'],
                   project_worker_cap=snap['global_workers'],purpose_subceilings=scope['purpose_ceilings'],
                   maximum_attempts=1,source_specification=manifest,valid_from=None,valid_until=None,
                   institutional_permission=None,confirmation=None,applied=False)
    save('AUTHORITY.PROPOSAL.PRIVATE.json',resources)
    print('Verified six conditions,',len(frozen),'units,',sum(len(r['segments']) for r in records.values()),'slots')
    print('Settled, outstanding, balance, proposed limit:',snap['actual'],snap['outstanding'],snap['remaining'],resources['proposed_project_ceiling'])


if __name__=='__main__':
    import sys
    os.umask(0o077)
    build(Path(sys.argv[1]),Path(sys.argv[2]))
