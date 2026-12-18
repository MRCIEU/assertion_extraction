"""Read-only scientific callbacks for the central semantic handoff service."""
from pathlib import Path
from freeze import read_bound, check, stable_hash, load_tokenizer
from schema_study.source_grounded import finding_analysis as paired
from schema_study.source_grounded import finding_protocol as dual
from schema_study.source_grounded.paired_semantics import diagnostic_summary, estimate
import statement_package as client


def owner_group(c):
    return {'difficult':'cross_sentence','shared':'same_sentence','pilot':'pilot'}[c['group']]


def verify_panel(package):
    """Reconstruct source prompts and their execution tokens on a scheduled CPU node."""
    parts=client.verify(package)
    check(client.revision(package),'Retired release')
    model=read_bound(parts['model'])
    tok,tid=load_tokenizer(model)
    check(tid==read_bound(parts['tokenizer'])['identity'],'Different tokenizer')
    for stage,ref in parts['batches'].items():
        spec=read_bound(package['verified_inputs'][stage])
        client.validate_rows(stage,ref,spec,tok,stable_hash(model))
    return [dict(key=c['candidate_id'],source_key=c['source_key'],group=owner_group(c),
                 reference_positive=bool(c['gold']['relations'])) for c in read_bound(parts['cases'])]


def processor(package_ref):
    def callback(record,previous,root):
        pkg=read_bound(package_ref)
        check(client.revision(pkg),'Different protocol')
        return client.process(pkg,record['stage'],record,Path(root),
                              read_bound(previous) if previous is not None else None)
    return callback


def replay_for(evidence_ref):
    """Replay sealed data rather than trusting a saved release flag or summary."""
    def replay(package,stages,evidence):
        check(read_bound(evidence_ref)==evidence and set(stages)==set(list(dual.STAGES)[:3]),
              'Unexpected evidence')
        parts=client.verify(package)
        cases=read_bound(parts['cases'])[:8]
        ds=stages['diagnostics']
        src=stages['controls_source']
        js=stages['controls_judge']
        outputs={}
        for stage,r in stages.items():
            check(r==read_bound(evidence[stage]) and r['package']==stable_hash(package)
                  and r['stage']==stage,'Changed receipt')
            ref=src['next_requests'] if stage=='controls_judge' else parts['batches'][stage]
            outputs[stage]=client.response(package,stage,ref,r['receipt'])
            check(outputs[stage]==read_bound(r['raw']),'Changed locked results')
        diag=[]
        rows=read_bound(parts['diagnostic_key'])['rows']
        for row,q in zip(rows,read_bound(parts['batches']['diagnostics'])):
            r=outputs['diagnostics'][q['cache_key']]
            label,ok=dual.parse(q,r['raw'],r['finish_reason']=='eos')
            diag.append(dict(key=q['cache_key'],expected=row['expectation'],observed=label['p1'],
                             parseable=ok,causal_probe=row['case']=='association_causation'
                             and row['expectation']=='neutral'))
        baseline=diagnostic_summary(rows,[x['observed'] for x in diag])
        check(all(stable_hash(v)==stable_hash(ds['assessment'][k]) for k,v in baseline.items()),
              'Different diagnostic assessment')
        inventory=paired.inventories(cases,outputs['controls_source'])
        check(inventory==read_bound(src['inventory']) and
              client.predecessor(js['receipt'])==evidence['controls_source'],'Different inventory')
        model=read_bound(parts['model'])
        tok,tid=load_tokenizer(model)
        check(tid==read_bound(parts['tokenizer'])['identity'],'Tokenizer')
        requests,links=paired.derive(cases,read_bound(parts['schema']),inventory,stable_hash(model),
                                    tok,'controls_judge')
        check(requests==read_bound(src['next_requests']) and links==read_bound(src['links']),
              'Foreign derived requests')
        positions=paired.analyse(inventory,links,requests,outputs['controls_judge'])
        controls=paired.controls(cases,inventory,positions)
        check(positions==read_bound(js['positions']) and controls==js['assessment'],'Different outcomes')
        observed=[dict(key=c['case'],group=owner_group(c),traceable=c['terminal'],
                       usable_pair=c['usable'],relation_retained=c['usable'] and not c['both_zero'])
                  for c in controls]
        measurements=evidence['measurements']
        for category,stage in [('source','controls_source'),('judge','controls_judge')]:
            raw=outputs[stage]
            m=measurements[category]
            check(len(raw)==m['requests'] and sum(r['completion_tokens'] for r in raw.values())==
                  m['generated'] and abs(sum(r['request_elapsed_seconds'] for r in raw.values())-
                  m['generation_seconds'])<0.01 and m['input_stress_ratio']>=1 and
                  m['startup']+m['validation']+m['persistence']+m['generation_seconds']
                  >=stages[stage]['receipt']['actual']-1,'Missing allocation costs')
        costs=estimate(measurements,48,61)
        checks=evidence['checks']
        decision=paired.release(baseline,controls,checks,costs)
        decision['checks']['source_review']=all(checks.get(k) is True for k in (
            'masking','evidence','no_systematic_failure','both_completeness_levels'))
        decision['passed']=all(decision['checks'].values())
        return dict(decision,estimate=costs,package=stable_hash(package),evidence=evidence_ref),diag,observed,checks
    return replay


def assess(package,evidence_ref):
    evidence=read_bound(evidence_ref)
    stages={k:read_bound(evidence[k]) for k in list(dual.STAGES)[:3]}
    return replay_for(evidence_ref)(package,stages,evidence)[0]
