"""Paired descriptive analysis on a deliberately balanced reference-positive pilot."""
from collections import Counter, defaultdict
from datetime import datetime
from math import ceil, isfinite
from statistics import mean

from .measure import coverage
from .pilot import check, STRATA
from .statement_protocol import LABELS, diagnostics

STAGES = {'diagnostics':(48,32,600), 'controls_source':(8,2048,1500),
          'controls_judge':(32,256,1500), 'pilot_source':(48,2048,6600),
          'pilot_judge':(192,256,4200)}
LIMITS = (3600,10800)


def preflight(stage, history, scope, now):
    """Read-only owner checklist. Never grants, reserves, submits or reconciles."""
    check(stage in STAGES and now.tzinfo, 'Stage or clock')
    start, end = [datetime.fromisoformat(scope[k]) for k in ('start','end')]
    check(start <= now and (end-start).total_seconds()<=30*86400 and
          (end-now).total_seconds()>=STAGES[stage][2], 'Expired or shortened authority')
    check(all(scope[k] is True for k in ('institution','owner','priority','ledger_ok','unique')),
          'Missing permission or conflicting commitment')
    seen=set()
    requested=[0,0]
    charged=[0,0]
    for r in history:
        name=r['stage']
        check(name in STAGES and name not in seen and r['state']=='settled'
              and str(r['job']).isdigit(), 'Unresolved or duplicate execution')
        seen.add(name)
        check(0<=r['actual']<=r['requested']<=STAGES[name][2], 'Allocation overrun')
        i=int(name.startswith('pilot'))
        requested[i]+=r['requested']
        charged[i]+=r['actual']
    check(stage not in seen, 'Stage already consumed')
    i=int(stage.startswith('pilot'))
    cost=STAGES[stage][2]
    check(scope['uncommitted_seconds']>=cost and max(requested[i],charged[i])+cost<=LIMITS[i],
          'Insufficient budget')
    accepted={x['stage'] for x in history if x['accepted'] is True}
    if stage.endswith('judge'):
        check(stage.replace('judge','source') in accepted, 'Missing inventory')
    if i:
        check(scope.get('release_passed') is True and set(list(STAGES)[:3])<=accepted,
              'Pilot not released')
    return cost


def diagnostic_summary(rows, labels):
    diagnostics(rows)
    check(len(labels)==len(rows), 'Lost diagnostic row')
    matrix={k:Counter() for k in LABELS}
    groups=defaultdict(Counter)
    paired=defaultdict(dict)
    opened=[]
    causal=0
    for row,label in zip(rows,labels):
        check(label in (*LABELS,'unassessable'), 'Unknown judgement')
        key=row['case']
        truth=row['expectation']
        paired[key,row['direction']][row['mask']]=label
        if truth is None:
            opened.append(dict(case=key,mask=row['mask'],direction=row['direction'],observed=label))
            continue
        matrix[truth][label]+=1
        causal+=int(key=='association_causation' and label=='entailment')
        for group in (key,row['mask']):
            groups[group]['total']+=1
            groups[group]['agree']+=int(truth==label)
            groups[group][truth+'->'+label]+=1
    check(len(paired)==24 and all(set(x)=={'named','masked'} for x in paired.values()), 'Variants')
    return dict(agreement=sum(v[k] for k,v in matrix.items()),matrix=matrix,by_group=dict(groups),
                open=opened,causal_errors=causal,unavailable=labels.count('unassessable'),
                mask_changes=sum(x['named']!=x['masked'] for x in paired.values()))


def score(candidate, corpus, condition, status, inventory, parts, forward, reverse):
    """Keep every position. A known miss has no semantic support assessment."""
    n=inventory['N']
    row=dict(candidate=candidate,corpus=corpus,condition=condition,status=status,
             finding='fixed_inventory',N=n,K=None,unknown=None,completeness=None,support=None)
    check(status in ('positive','miss','invalid','missing'), 'Extraction state')
    if n is None:
        check(not inventory['eligible'], 'Lost denominator')
        return row
    ids=[x['unit']['id'] for x in inventory['records']]
    check(inventory['eligible'] and len(set(ids))==len(ids)==n>0, 'Reduced denominator')
    if status!='positive':
        return dict(row,K=0,unknown=0) if status=='miss' else dict(row,unknown=n)
    check(parts and set(reverse)<=set(ids) and set(forward)<=set(parts), 'Unrelated judgement')
    tally=Counter(reverse.get(k,'unknown') for k in ids)
    check(set(tally)<={'covered','uncovered','unknown'}, 'Invalid reverse label')
    support={}
    for component in ('relation','entity','all'):
        c=Counter(forward.get(k,'unassessable') for k,v in parts.items()
                  if component in ('all',v['kind']))
        check(set(c)<=set(LABELS)|{'unassessable'}, 'Invalid forward label')
        m=sum(c.values())
        support[component]=dict(counts=dict(c),denominator=m,
                                fraction=c['entailment']/m if m and not c['unassessable'] else None)
    return dict(row,K=tally['covered'],unknown=tally['unknown'],support=support,
                completeness=None if tally['unknown'] else tally['covered']/n)


def summarise(rows):
    out=coverage(rows,design='balanced_pilot')
    positives=[r for r in rows if r['status']=='positive']
    values=[r['completeness'] for r in positives if r['completeness'] is not None]
    assessable=[r for r in positives if r['completeness'] is not None]
    total=sum(r['N'] for r in assessable)
    counts={k:sum((Counter(x['support'][k]['counts']) for x in positives if x['support']),Counter())
            for k in ('relation','entity','all')}
    metrics={}
    for kind,c in counts.items():
        n=sum(c.values())
        metrics[kind]=dict(eligible=n,unavailable=c['unassessable'],
                           fraction=c['entailment']/n if n and not c['unassessable'] else None)
    sensitivity={}
    for name,lo,hi in [('single',1,1),('two',2,2),('three_or_more',3,float('inf'))]:
        group=[r for r in assessable if lo<=r['N']<=hi]
        sensitivity[name]=dict(n=len(group),zero=sum(x['K']==0 for x in group),
                               retained=sum(x['K'] for x in group),units=sum(x['N'] for x in group))
    out.update(by_inventory_size=sensitivity,support_metrics=metrics,assessable=len(values),unavailable=len(positives)-len(values),
               statuses=Counter(r['status']for r in rows),support=counts,
               mean_complete_cases=mean(values) if values else None,
               pooled_complete_cases=sum(x['K'] for x in assessable)/total if total else None,
               zero_fraction=values.count(0)/len(values) if values else None,
               supported_zero=sum(x['support']['all']['fraction']==1 and x['completeness']==0
                                  for x in assessable))
    return out


def paired(left,right):
    """Order by original IDs even when the secondary comparison changes strata."""
    other={r['candidate']:r for r in right}
    check(len(left)==len(right)==len(other)==len({x['candidate'] for x in left})
          and {x['candidate'] for x in left}==set(other),'Candidate mismatch')
    groups=defaultdict(list)
    for a in left:
        b=other[a['candidate']]
        check(a['corpus']==b['corpus'] and a['N']==b['N'] and a['inventory_id']==b['inventory_id'],
              'Different sources')
        key='unresolved'
        if {a['status'],b['status']}<={'positive','miss'}:
            key=STRATA[a['status']=='positive',b['status']=='positive'].replace('P0','left').replace('P3','right')
        groups[key].append((a,b))
    answer={}
    for key,pairs in groups.items():
        x,y=zip(*pairs)
        known=[(a,b) for a,b in pairs if a['N'] is not None]
        low=sum((a['K'] or 0)-(b['K'] or 0)-b['unknown'] for a,b in known)
        high=sum((a['K'] or 0)+a['unknown']-(b['K'] or 0) for a,b in known)
        answer[key]=dict(n=len(pairs),left=summarise(x),right=summarise(y),
                         difference_bounds=[low,high] if known else None)
    return answer


def estimate(measured, source_count, positive_count):
    """Per-stage stress extrapolation. Include startup, checking, I/O and exit time."""
    result={}
    for k,n,cap in [('source',source_count,2048),('judge',positive_count*2,256)]:
        m=measured[k]
        check(all(isfinite(x) and x>=0 for x in m.values()) and
              min(m['requests'],m['generated'],m['generation_seconds'])>0,'Missing timing')
        per=m['generation_seconds']/m['generated']
        fixed=m['startup']+m['validation']+m['persistence']+90
        gen=max(m['generated']/m['requests'],1)
        result[k]=dict(central=ceil(fixed+n*per*gen),
                       conservative=ceil(fixed+1.30*n*per*cap*max(1,m['input_stress_ratio'])),
                       generation_includes_prefill=True)
    return result


def release(diag, controls, engineering, estimate_seconds):
    check(len(controls)==len({x['case'] for x in controls})==8 and
          Counter(x['group'] for x in controls)=={'difficult':4,'shared':4}, 'Wrong control panel')
    usable=[x for x in controls if x['usable']]
    flags=Counter(k for r in controls for k in set(r['flags']))
    critical={'target_substitution','unmasked_alias','negation','qualification','condition',
              'antecedent_review','association_to_cause','strengthening','unresolved_reference'}
    checks=dict(terminal=all(x['terminal'] for x in controls),six=len(usable)>=6,
                difficult=sum(x['group']=='difficult' for x in usable)>=2,
                shared=sum(x['group']=='shared' for x in usable)>=2,
                no_repeated_flags=all(flags[k]<2 for k in critical),
                complete_diagnostics=diag['unavailable']==0,
                agreement=diag['agreement']>=29,neutral=diag['matrix']['neutral'].get('neutral',0)>7,
                causality=diag['causal_errors']<2,nonzero=any(not x['both_zero'] for x in usable),
                engineering=all(engineering.get(k) is True for k in
                                ('identity','no_truncation','no_leakage','no_duplicate','tests',
                                 'protocol','priority','authority','receipt_integrity','no_context_promotion',
                                 'no_systematic_identity_or_qualifier_loss')),
                capacity=all(0<estimate_seconds[k]['conservative']<=STAGES['pilot_'+k][2]
                             for k in ('source','judge')))
    return dict(checks=checks,passed=all(checks.values()),flags=flags,usable=len(usable),
                double_zero=sum(r['both_zero'] for r in usable),human_verified=False)
