"""Offline owner import, immutable response processing and bounded next-input derivation.

This CLI has no scheduler, ledger or model-generation entry point.
"""
import argparse
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone
from schema_study.execution.bp1_smoke import check_population, timing_identity

from freeze import freeze, read, read_bound, file_hash, load_tokenizer, stable_hash, check
from schema_study.source_grounded.evidence_runtime import protocol, row_for
from schema_study.source_grounded.statement_protocol import VERSION, REVISION, judge
from schema_study.source_grounded.statement_analysis import (
    audit_records)
from schema_study.source_grounded.paired_semantics import (
    diagnostic_summary, release, estimate, STAGES, LIMITS)
from schema_study.semantics.semantic_runtime import verify_results
from schema_study.source_grounded import finding_protocol as dual, finding_analysis as paired


def revision(parts):
    check(parts['protocol'] in (VERSION,dual.VERSION),'Unknown protocol')
    return parts['protocol']==dual.VERSION


def rules():
    return dict(traceable=48,agreement=29,neutral_minimum=8,max_false_causal_entailment=1,
                usable=6,difficult=2,shared=2,all_relation_zero='investigate_and_hold',
                all_full_zero='report',repeated_identity_or_qualification='hold',
                authority='central_only',eligibility='two_complete_inventories_and_both_controls')



def reference(p):
    return dict(path=str(p.resolve()),sha256=file_hash(p))


def code_identity():
    root=Path(__file__).resolve().parents[2]
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    check(not subprocess.check_output(['git','status','--porcelain'],cwd=root),'Dirty source')
    return rev


def verify(package):
    revised=revision(package)
    stages=dual.STAGES if revised else STAGES
    check(package['commit']==code_identity() and package['enabled'] is False
          and package['protocol'] in (VERSION,dual.VERSION),'Version changed or mutable approval')
    check(package['maximum_seconds']==sum(x[2] for x in stages.values())
          and tuple(package['limits'])==LIMITS and package['maximum_open']==1
          and package['automatic_retry'] is False and package['requeue'] is False
          and package['binding']=='semantic-task-v2','Budget drift')
    parts=read_bound(package['inputs'])
    check(parts['execution_enabled'] is False and parts['protocol']==package['protocol'] and
          set(package['verified_inputs'])==set(parts['batches'])==
          {'diagnostics','controls_source','pilot_source'},'Wrong package inputs')
    for k in ('diagnostic_key','model','cases','schema','source_audit','sample','tokenizer'):
        read_bound(parts[k])
    for k,r in parts['batches'].items():
        qs=read_bound(r)
        check(len(qs)==len({x['cache_key'] for x in qs})==STAGES[k][0],'Incorrect batch')
        check(all(q['protocol']['maximum']==STAGES[k][1] for q in qs),'Token cap')
    check(stable_hash(package['contracts'])==stable_hash({k:protocol(k,revised)for k in STAGES}),'Rule drift')
    check(read_bound(package['independent_check'])['source']==package['inputs']['sha256'],'Review drift')
    cases=read_bound(parts['cases'])
    if revised:
        from positive_panel import panel_check
        amendment=read_bound(parts['amendment'])
        parent=read_bound(amendment['parent'])
        old=read_bound(parent['inputs'])
        past=read_bound(old['cases'])
        panel_check(cases,past,read_bound(parts['schema']))
        check(read_bound(amendment['archive'])['cases']==[past[i] for i in (0,1,3)],'Historical controls')
        check(read_bound(package['independent_check'])['controls']==[1]*8
              and package['design_possible'] is True and
              package['gates']==rules() and package['expiry_no_later_than']==parent['expiry_no_later_than']
              and package['previous']==amendment['parent'] and package['requests']==258
              and package['output_tokens']==155648,'Frozen design drift')
        for stage in ('pilot_source','controls_source'):
            subset=cases[8:] if stage=='pilot_source' else cases[:8]
            for c,q in zip(subset,read_bound(parts['batches'][stage])):
                check(q['body']==dual.prior.source_body(c['content']),'Source leakage')
        for r,q in zip(dual.prior.diagnostics(read_bound(parts['diagnostic_key'])['rows']),
                       read_bound(parts['batches']['diagnostics'])):
            check(r==(q['body'],q['protocol']['variant']),'Diagnostic leakage')
    possible=[bool(x['gold']['relations']) for x in cases[:8]]
    check(len(cases)==56 and package['design_possible']==(
        sum(possible)>=6 and sum(possible[:4])>=2 and sum(possible[4:])>=2),'Incorrect control gate')
    for stage,item in package['verified_inputs'].items():
        spec=read_bound(item)
        check(spec==stage_spec(parts,stage,parts['batches'][stage],cases),
              'Unbound item or changed provenance')
    return parts


def stage_spec(parts,stage,ref,cases,links=None):
    frame=cases[:8] if stage=='controls_source' else cases[8:]
    origins={}
    if links is not None:
        for link in links:
            for key in link['directions'].values():
                ctx=[link['corpus'],link['split']]
                check(origins.setdefault(key,ctx)==ctx,'Mixed evidence within request')
    items=[]
    contexts=[]
    for i,q in enumerate(read_bound(ref)):
        if stage=='diagnostics':
            dataset,split='synthetic','diagnostic'
        elif stage.endswith('judge'):
            dataset,split=origins[q['cache_key']]
        else:
            check(q['cache_key']==frame[i]['source_key'],'Source permutation')
            dataset,split=frame[i]['corpus'],frame[i]['split']
        contexts.append([dataset,split])
        items.append(dict(item_id=q['cache_key'],input_sha256=q['input_ids_sha256'],
                          input_tokens=q['input_tokens'],target_tokens=0,output_tokens_max=STAGES[stage][1],
                          condition=dict(setting='zero_shot',dataset=dataset,split=split,
                                         entity='not_applicable',predicate='not_applicable')))
    return dict(requests=ref,items=items,contexts=contexts,version=parts['protocol'],stage=stage,
                population=stable_hash([parts['frame_hash'],stage,ref]),preparation_verified=True,
                complete=False,owner_acceptance_required=True)


def validate_rows(stage,ref,spec,tok,mid):
    rows=[row_for(q,stage,tok,mid,32768,spec["version"]==dual.VERSION) for q in read_bound(ref)]
    check_population('inference',rows,dict(max_requests=len(rows),max_new_tokens=STAGES[stage][1],
        max_sequence_tokens=32768,max_total_input_tokens=sum(i['input_tokens'] for i in spec['items'])))
    check(len(rows)==len(spec['items']),'Item count')
    for r,i in zip(rows,spec['items']):
        check(timing_identity(r)['request_id']==i['item_id'] and
              stable_hash(tok.encode(r['prompt'],add_special_tokens=False))==i['input_sha256'],
              'Encoded execution input changed')


def pack(folder, cross, output, expiry):
    stamp=datetime.fromisoformat(expiry)
    now=datetime.now(timezone.utc)
    check(stamp.tzinfo is not None and 0<(stamp-now).total_seconds()<=30*86400,'UTC deadline')
    parts=read(folder/'inputs.json')
    test=read(cross)
    check(test['all_identities'] and test['source']==file_hash(folder/'inputs.json'),'Unverified cases')
    cases=read_bound(parts['cases'])
    model=read_bound(parts['model'])
    check(model['revision']==REVISION and model['precision']=='bf16' and model['quantization']=='none'
          and model['local_files_only'] is True and model['seed']==13 and not model['enable_thinking'],
          'Base revision')
    tok,ident=load_tokenizer(model)
    check(ident==read_bound(parts['tokenizer'])['identity'],'Tokenizer mismatch')
    output.mkdir(mode=0o700,parents=True,exist_ok=True)
    verified={}
    for stage,ref in parts['batches'].items():
        spec=stage_spec(parts,stage,ref,cases)
        validate_rows(stage,ref,spec,tok,stable_hash(model))
        verified[stage]=freeze(output/(stage+'.json'),spec)
    task=dict(protocol=VERSION,commit=code_identity(),inputs=reference(folder/'inputs.json'),
              independent_check=reference(cross),enabled=False,verified_inputs=verified,
              contracts={k:protocol(k) for k in STAGES},limits=LIMITS,maximum_seconds=14400,
              maximum_open=1,automatic_retry=False,requeue=False,expiry_no_later_than=expiry,
              effective_expiry='minimum of stated deadline, approval + 30 days and all parent permissions',
              dependencies=dict(diagnostics=[],controls_source=[],controls_judge=['controls_source'],
                                pilot_source=['diagnostics','controls_source','controls_judge','release'],
                                pilot_judge=['pilot_source','release']),
              hardware=dict(gres='gpu:rtx_3090:1',account='sscm013902',partition='gpu',qos='normal',
                            cpus=4,memory_mib=32768,accessible_mib=23000),
              gates=dict(traceable=48,agreement=29,neutral_minimum=8,max_false_causal_entailment=1,
                         usable=6,difficult=2,shared=2,all_zero='hold',repeated_identity_or_qualification='hold'),
              design_possible=test['potential']>=6 and test['difficult']>=2,
              requirements=['institution and owner approval','matching purpose and parent limits',
                            'central authority and canonical settlement','preserve formal commitments',
                            'no conflicts or earlier equivalent releases','signed stage and input binding'],
              output_root=str(output.parent/'outputs'),binding='semantic-task-v2',
              deduplication='use complete original cache keys, all history and outstanding reservations',
              downstream='only derive from sealed inventories with this commit and verified predecessor receipt',
              recovery='inspect intents, terminal allocations and sealed outputs first. No generation replay.')
    if revision(parts):
        old=read_bound(parts['amendment'])['parent']
        check(read_bound(old)['expiry_no_later_than']==expiry,'Expiry changed')
        task.update(protocol=dual.VERSION,previous=old,binding='semantic-task-v2',gates=rules(),
                    design_possible=test['controls']==[1]*8,contracts={k:protocol(k,True) for k in STAGES},
                    requests=sum(s[0] for s in dual.STAGES.values()),
                    output_tokens=sum(s[0]*s[1] for s in dual.STAGES.values()),
                    receipts=['predictions.PRIVATE.jsonl','semantic_results.PRIVATE.json','SEMANTIC_COMPLETE',
                              'stage.json','central settlement required'])
    verify(task)
    return freeze(output/'REQUEST.PRIVATE.json',task)


def predecessor(record):
    plan=read_bound(record['manifest'])
    task=read_bound(plan['manifests']['task'])
    return read_bound(task['source_acceptance'])['previous']


def response(package, stage, request, record):
    """Require a centrally accepted settlement reference and the exact source release."""
    check(record['state']=='settled' and record['accounting']['state']=='COMPLETED' and
          record['accounting']['exit_code']=='0:0' and record['accepted_by_owner'] is True
          and record['job_id'].isdigit() and record['stage']==stage and
          0<record['actual']<=record['requested']<=STAGES[stage][2], 'Unsettled execution')
    m=read_bound(record['manifest'])
    task=read_bound(m['manifests']['task'])
    check(m['repository_commit']==package['commit'] and task['rows']==request
          and task['stage']==stage and task['version']==package['binding']
          and record['execution_id']==m['execution_id'],'Owner binding mismatch')
    if revision(package):
        gate=read_bound(task['source_acceptance'])
        check(read_bound(gate['package'])==package and gate['complete'] is True
              and gate['stage']==stage and gate['requests']==request and
              m['resources']['walltime_seconds']==record['requested'],'Settlement mismatch')
        if stage.endswith('judge'):
            check(read_bound(gate['previous'])['next_requests']==request,'Previous receipt mismatch')
        if stage.startswith('pilot'):
            check(gate['release']==record['release'],'Release mismatch')
    receipt=verify_results(m['output_dir'],m['resource_identity'])
    check(receipt['resource_record_id']==m['execution_id'],'Different allocation')
    return audit_records(read_bound(request),receipt)


def process(package, stage, record, output, previous=None):
    parts=verify(package)
    from schema_study.source_grounded import statement_analysis
    api=paired if revision(package) else statement_analysis
    pilot=stage.startswith('pilot')
    cases=read_bound(parts['cases'])[8:] if pilot else read_bound(parts['cases'])[:8]
    output.mkdir(parents=True,exist_ok=True,mode=0o700)
    if pilot:
        check(package['design_possible'] and read_bound(record['release'])['passed'] is True and
              read_bound(record['release'])['package']==stable_hash(package),'Pilot disabled')
    if stage.endswith('judge'):
        check(previous and previous['package']==stable_hash(package)
              and previous['stage']==stage.replace('judge','source'),'Missing source link')
        req=previous['next_requests']
    else:
        req=parts['batches'][stage]
    if revision(package) and stage.endswith('judge'):
        parent=read_bound(predecessor(record))
        check(parent==previous and previous['receipt']['accepted_by_owner'] is True,
              'Source not centrally accepted')
        base=stage.replace('judge','source')
        old=response(package,base,parts['batches'][base],previous['receipt'])
        check(api.inventories(cases,old)==read_bound(previous['inventory']),'Inventory substitution')
        model=read_bound(parts['model'])
        tok,tid=load_tokenizer(model)
        check(tid==read_bound(parts['tokenizer'])['identity'],'Tokenizer drift')
        replay,links=api.derive(cases,read_bound(parts['schema']),read_bound(previous['inventory']),
                                stable_hash(model),tok,stage)
        check(replay==read_bound(req) and links==read_bound(previous['links']),'Modified derivation')
    outputs=response(package,stage,req,record)
    raw=freeze(output/'locked-outputs.json',outputs)
    data=dict(stage=stage,raw=raw,package=stable_hash(package),receipt=record)
    if stage=='diagnostics':
        key=read_bound(parts['diagnostic_key'])
        locked=read_bound(raw)
        labels=[judge('diagnostic',q['body'],locked[q['cache_key']]['raw'],
                      locked[q['cache_key']]['finish_reason']=='eos')['p1'] for q in read_bound(req)]
        data['assessment']=diagnostic_summary(key['rows'],labels)
        if revision(package):
            data['assessment']['deteriorations']=[k for k,v in key['baseline']['by_group'].items()
                if data['assessment']['by_group'][k]['agree']<v.get('agree',0)]
    elif stage.endswith('source'):
        inv=freeze(output/'inventory.json',api.inventories(cases,outputs))
        model=read_bound(parts['model'])
        tok,tid=load_tokenizer(model)
        check(tid==read_bound(parts['tokenizer'])['identity'],'Tokenizer mismatch')
        rows,links=api.derive(cases,read_bound(parts['schema']),read_bound(inv),stable_hash(model),tok,
                          stage.replace('source','judge'))
        data.update(inventory=inv,next_requests=freeze(output/'directions.json',rows),
                    links=freeze(output/'mapping.json',links),skip_empty=not rows)
        if rows:
            next_stage=stage.replace('source','judge')
            spec=stage_spec(parts,next_stage,data['next_requests'],cases,links)
            validate_rows(next_stage,data['next_requests'],spec,tok,stable_hash(model))
            data['spec']=freeze(output/'judge-inputs.json',spec)
        elif revision(package):
            results=api.analyse(read_bound(inv),links,[],{})
            data['positions']=freeze(output/'unavailable-positions.json',results)
            data['assessment']=api.report(cases,results) if pilot else api.controls(cases,read_bound(inv),results)
        elif not pilot:
            data['no_usable_controls']=True
    else:
        inv=read_bound(previous['inventory'])
        results=api.analyse(inv,read_bound(previous['links']),read_bound(req),outputs)
        data['positions']=freeze(output/'positions.json',results)
        if pilot:
            data['assessment']=api.report(cases,results)
            blind,key=api.blind_review(cases,inv,results)
            data['blinded']=freeze(output/'blinded.json',blind)
            data['key']=freeze(output/'key.json',key)
        else:
            data['assessment']=api.controls(cases,inv,results)
    return freeze(output/'stage.json',data)


def arguments(argv=None):
    class Once(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if getattr(namespace,self.dest,None) is not None:
                parser.error('Repeated binding')
            setattr(namespace,self.dest,values)
    parser=argparse.ArgumentParser(allow_abbrev=False)
    sub=parser.add_subparsers(dest='command',required=True)
    for name,keys in [('pack','folder cross output expiry'),('verify','package'),
                      ('process','package stage receipt output'),('assess','package evidence output')]:
        p=sub.add_parser(name,allow_abbrev=False)
        for k in keys.split():
            p.add_argument('--'+k,type=str if k in ('expiry','stage') else Path,required=True,
                           action=Once,choices=tuple(STAGES) if k=='stage' else None)
        if name=='process':
            p.add_argument('--previous',type=Path,action=Once)
    return parser.parse_args(argv)


def main(args):
    os.umask(0o077)
    if args.command=='pack':
        check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
        pack(args.folder,args.cross,args.output,args.expiry)
    else:
        pkg=read(args.package)
        verify(pkg)
        if args.command=='process':
            check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
            process(pkg,args.stage,read(args.receipt),args.output,read(args.previous) if args.previous else None)
        elif args.command=='assess':
            evidence=read(args.evidence)
            d,c=[read_bound(evidence[k]) for k in ('diagnostics','controls_judge')]
            check(d['stage']=='diagnostics' and c['stage']=='controls_judge'
                  and d['package']==c['package']==stable_hash(pkg),'Incorrect evidence')
            pilot=read_bound(read_bound(pkg['inputs'])['cases'])[8:]
            combos=sum(c['secondary']['status']=='valid_positive' for c in pilot)+48
            check(combos<=96,'Too many assertions')
            if revision(pkg):
                from finding_handoff import assess
                freeze(args.output,assess(pkg,reference(args.evidence)))
                print('PASS scientific replay only. No authority or automatic release.')
                return
            costs=estimate(evidence['measurements'],48,combos)
            decision=release(d['assessment'],c['assessment'],evidence['checks'],costs)
            check(pkg['design_possible'] or not decision['passed'],'Controls inconsistent')
            freeze(args.output,dict(decision,estimate=costs,package=stable_hash(pkg),evidence=reference(args.evidence)))
    print('PASS offline only. No execution authority or reservation created.')


if __name__=='__main__':
    main(arguments())
