"""CPU verification of the frozen inputs and prepared slots. No scheduler writes."""
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import re

from schema_study.design.joint_contract import identity
from schema_study.design.study_package import VERSION, verify_bundle
from schema_study.execution.accepted_runtime import partition_rows
from schema_study.execution.axis_submission import check_slot
from schema_study.execution.experiment_governance import (
    atomic_json, canonical_condition, file_hash, read_bound)
from schema_study.execution.resource_contract import digest, require, utc_now
from schema_study.extraction.joint_extraction import ordered_examples, validate_configuration

IDS = tuple('formal-v2.'+x for x in ('B.E2.P0','C.E0.P3','C.E1.P3','B.E2.P1','B.E2.P2','C.E3.P3'))
COUNTS = {'biored/train':18725,'biored/dev':6007,'biored/test':6275,'bc8/bc8':26590}
REPO = Path(__file__).resolve().parents[3]


def read(p):
    return json.loads(Path(p).read_text())


def ref(p):
    return {'path':str(p.resolve()),'sha256':file_hash(p)}


def policy():
    config = read(REPO/'configs/formal_axis_extension/scope.json')
    require(tuple(row[0] for row in config['conditions']) == IDS and config['state']=='proposal',
            'Wrong scientific scope')
    return config


def training_order(candidates, cid, epochs):
    rows = [dict(example_id=identity([VERSION,cid,i]),candidate_id=i) for i in candidates]
    return identity([[r['example_id'] for r in ordered_examples(rows,13,e)] for e in range(epochs)])


def verify_partition(rows, descriptors):
    received=set()
    for part in descriptors:
        keys=[r['example_id'] for r in partition_rows(rows,part)]
        require(len(keys)==len(set(keys)) and not received.intersection(keys),'Partition overlap')
        received.update(keys)
    require(len(received)==len(rows) and received=={r['example_id'] for r in rows},'Incomplete split')


def populations(bundle):
    data=verify_bundle(bundle['path'])
    require(data['counts']==COUNTS,'Frozen population changed')
    db=sqlite3.connect(Path(data['database']['path']).as_uri()+'?mode=ro',uri=True)
    try:
        ids={}
        for name,n in COUNTS.items():
            keys=[i for i, in db.execute('SELECT candidate_id FROM candidates WHERE dataset=? AND split=? ORDER BY candidate_id',name.split('/'))]
            require(len(keys)==len(set(keys))==n and identity(keys)==data['population_hashes'][name],
                    'Wrong ordered population')
            ids[name.split('/')[1]]=keys
        require(len(set().union(*ids.values()))==sum(COUNTS.values()),'Repeated cross-split candidate')
        return data,ids
    finally:
        db.close()


def verify_slots(plan, training, evaluation, ids):
    co=plan['condition']
    cid=co['condition_id']
    specs={mode:read_bound(r) for mode,r in plan['mode_specs'].items()}
    require(len(specs['train'])==1 and [s['split'] for s in specs['evaluate']]==['dev','test','bc8'],
            'Supervised splits changed')
    slots=[read_bound(x) for x in plan['slots']]
    require(len(slots)==len(training)+len(evaluation),'Unexpected slot count')
    parts={s:[] for s in ('dev','test','bc8')}
    seen=set()
    for i,slot in enumerate(slots):
        train=i<len(training)
        mode='train' if train else 'evaluate'
        n=i if train else i-len(training)
        unit=cid+('-train' if train else '-evaluate-%02d'%n)
        seconds=(training+evaluation)[i]*3600
        require((unit,n) not in seen and slot['unit_id']==unit and slot['segment']==n+1
                and slot['operation']==mode and slot['condition_id']==cid and not slot['enabled']
                and not slot['automatic_retry'] and slot['requires_training_completion']==(not train)
                and slot['requires_partial_predecessor']==(train and n>0)
                and slot['requires_hardware_receipt']==(cid==IDS[-1]),'Slot differs')
        seen.add((unit,n))
        r=slot['resources']
        require(r==dict(plan['profiles'][mode]['resources'],walltime_seconds=seconds)
                and r['gres']=='gpu:rtx_3090:1' and r['gpus']==r['nodes']==r['tasks']==1
                and r['min_gpu_memory_mib']>=23000 and 0<seconds<=79200 and r['account']==os.environ['SCHEMA_STUDY_ACCOUNT']
                and r['partition']=='gpu' and r['qos']=='normal','Resource mismatch')
        require([{k:v for k,v in x.items() if k!='partition'} for x in slot['specs']]==specs[mode],
                'Slot specifications changed')
        if co['group']=='C':
            require(slot['paired']==plan['evaluation_reuse'],'Unbound encoder panel')
        if not train:
            for x in slot['specs']:
                parts[x['split']].append(x.get('partition'))
        elif n==0 and cid!=IDS[-1]:
            check_slot(slot,dict(resources=r,formal_conditions=slot['specs'],
                       encoder_evaluation_reuse=slot.get('paired')),dict(unit_ids=[unit],retry_of=[]))
    for split,pp in parts.items():
        verify_partition([dict(candidate_id=k,example_id=identity([VERSION,cid,k])) for k in ids[split]],pp)
    return {s:[len(ids[s]) if h is None else h['expected_records'] for h in pp] for s,pp in parts.items()}


def templates(root):
    previous=read(root/'predicate_axis_completion_20261213/PREPARED.PRIVATE.json')
    a=read(root/'preparation/native_schema_capacity_20261205/final/RESUME_MANIFEST.FINAL.PRIVATE.json')
    b=read(root/'native_schema_completion_20261207/RESUME_MANIFEST.FINAL.PRIVATE.json')
    return {'C':{'train':previous['base_plan'],'evaluate':previous['eval_base_plan']},
            'B':{'train':read_bound(a['jobs']['qwen-complete-training']['manifest']),
                 'evaluate':read_bound(b['jobs']['qwen-test-1']['manifest'])}}


def verify(root, out):
    config=policy()
    prior=read(root/'experimental_development_20261216/RESUME.PRIVATE.json')
    require(prior['commit']==config['baseline'],'Unexpected baseline')
    registry=read_bound(prior['registry'])
    require(len(registry)==72 and sum(v['scientifically_accepted'] for v in registry.values())==6,
            'Refresh accepted scope')
    old=templates(root)
    for split in ('dev','test','bc8'):
        v=read_bound(registry['formal-v2.B.E2.P3']['accepted_evidence']['qwen_finetuned_'+split])
        coverage=v['primary']['coverage']
        require(coverage['execution_complete'] and coverage['expected']==COUNTS['bc8/bc8' if split=='bc8' else 'biored/'+split],
                'Accepted supervised population differs')
    adapter=old['B']['evaluate']['formal_conditions'][0]
    require(read_bound(adapter['completion_ref'])['total_steps']==1171 and
            read_bound(adapter['final_acceptance_ref'])['status']=='PASSED','Prior training evidence changed')
    read_bound(adapter['checkpoint_ref'])
    bundle=old['C']['train']['formal_refs']['dataset']
    data,ids=populations(bundle)
    matrix={x['condition_id']:x for x in read_bound(old['C']['train']['formal_refs']['matrix'])}
    hashed={}
    verified={}
    for cid,central,train,ev in config['conditions']:
        row=registry[cid]
        require(row['prepared'] and not any(row[k] for k in ('scientifically_accepted','submitted','running','incomplete','failed_validation')),
                'Resolve prior work first')
        plan=read_bound(row['plan'])
        co=plan['condition']
        g=co['group']
        require(co==matrix[cid]==canonical_condition(read_bound(row['condition_ref']))
                and co['seed']==13 and plan['bundle']==bundle and plan['starting_checkpoint'] is None
                and plan['previous_condition_weights_forbidden'] and not plan['execution_enabled']
                and plan['safe_exit_seconds']==900 and not plan['automatic_retry'],'Unfrozen condition')
        for name,n in COUNTS.items():
            s=plan['populations'][name]
            require(s['examples']==n and s['population_sha256']==data['population_hashes'][name],'Population drift')
        epochs=10 if g=='C' else 1
        evidence={}
        for mode,r in plan['mode_specs'].items():
            spec=read_bound(r)[0]
            cfg=read_bound(spec['config_ref'])
            validate_configuration(cfg,g,executing=True)
            template=old[g][mode]
            native=template['formal_conditions'][0]
            original=read_bound(native['config_ref'])
            require(spec['data_identity']==bundle['sha256'] and spec['condition_ref']==row['condition_ref']
                    and spec['bundle_ref']==bundle and spec['condition_sha256']==digest(co)
                    and spec['config_sha256']==digest(cfg) and spec['paths']==native['paths']
                    and spec['asset_receipt_ref']==native['asset_receipt_ref'],'Binding mismatch')
            if cid==IDS[-1]:
                original['runtime']['max_context_tokens']=max(x['input']['max'] for x in plan['inventory'].values())
            require(cfg==original,'Non-approved model or runtime change')
            if mode=='train':
                require(spec['stop_after_step']==1171*epochs and not spec.get('resume')
                        and not spec.get('checkpoint') and cfg['scientific']['epochs']==epochs,'Wrong trajectory')
            if mode=='evaluate' and g=='B':
                require(spec['training_configuration_ref']==read_bound(plan['mode_specs']['train'])[0]['config_ref'],
                        'Missing training configuration lineage')
            if cid!=IDS[-1]:
                hw=read_bound(spec['hardware_ref'])
                require(hw['status']=='VALIDATED' and hw['synthetic'] is False and hw['group']==g
                        and hw['operation']==mode and hw['configuration_sha256']==digest(cfg)
                        and hw['environment_sha256']==template['formal_binding']['environment_sha256']
                        and native['hardware_ref']==spec['hardware_ref'],'Missing applicable evidence')
                evidence[mode]=hw['job_id']
            else:
                require('hardware_ref' not in spec,'E3 evidence requires separate review')
            assets=read_bound(spec['asset_receipt_ref'])
            require(assets['status']=='VERIFIED' and assets['revision']==co['model_revision'],'Model identity differs')
            for item in assets['files']:
                file=item['path']
                if file not in hashed:
                    hashed[file]=file_hash(file)
                require(hashed[file]==item['sha256'],'Asset mismatch')
        if g=='C':
            panel=read_bound(plan['evaluation_reuse']['validation_panel'])
            require(panel['condition']==co and panel['configuration']==cfg and
                    panel['logit_atol']==panel['logit_rtol']==1e-5 and panel['same_discrete_predictions_required']
                    and len({x['example_id'] for x in panel['development']})==len(panel['development'])==32 and
                    all(x['candidate_id'] in ids['dev'] and x['example_id']==identity([VERSION,cid,x['candidate_id']])
                        and x['encoder_input_digest'] for x in panel['development']),'Invalid cache panel')
        verified[cid]=dict(plan=row['plan'],slots=plan['slots'],order_hash=training_order(ids['train'],cid,epochs),
                           partitions=verify_slots(plan,train,ev,ids),hardware_jobs=evidence,
                           steps=1171*epochs,epoch_count=epochs,
                           checkpoint_selection=cfg['scientific']['checkpoint_selection'],
                           planned_hours=central,requested_seconds=sum(train+ev)*3600)
        print('Verified',cid,flush=True)
    # The compute image may omit Git. Read the dedicated checkout's loose
    # branch reference and verify ancestry with Git in the release-side audit.
    branch='refs/heads/'+config['branch']
    require((REPO/'.git/HEAD').read_text().strip()=='ref: '+branch,'Wrong CPU checkout')
    revision=(REPO/'.git'/branch).read_text().strip()
    require(re.fullmatch('[0-9a-f]{40}',revision),'Invalid CPU checkout revision')
    result=dict(verified=verified,registry=prior['registry'],asset_files=len(hashed),as_of=utc_now(),
                source_commit=revision,
                verifier=ref(Path(__file__)),baseline=config['baseline'],synthetic=False,execution_enabled=False)
    atomic_json(out,result)


if __name__=='__main__':
    import sys
    os.umask(0o077)
    require(os.getenv('SLURM_JOB_ID') and 'login' not in os.uname().nodename,'Run on one CPU compute allocation')
    verify(REPO.parent.parent,Path(sys.argv[1]))
