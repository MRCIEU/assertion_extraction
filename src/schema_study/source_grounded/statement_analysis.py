"""Derive semantic requests from sealed inventories and reconstruct complete denominators."""
from collections import defaultdict, Counter
from random import Random

from schema_study.extraction_evaluation.joint_scoring import project_target, projection_maps
from .statement_protocol import parse_source, propositions, directions, bind, judge, stable_hash
from .paired_semantics import score, summarise, paired, STAGES
from .pilot import check


def audit_records(requests, receipts):
    """Never treat merely successful scheduling as observation of a valid response."""
    check(receipts['complete'] is True and not receipts['trailing_partial_line'], 'Partial receipt')
    rows=receipts['results']
    check(len(requests)==len(rows)==len({x['request_id'] for x in rows}),'Repeated or omitted request')
    found={}
    for q,r in zip(requests,rows):
        check(q['cache_key']==r['request_id']==r['cache_key'] and r['execution']==receipts['execution']
              and r['resource_record_id']==receipts['resource_record_id']
              and r['token_ids_sha256']==q['input_ids_sha256'] and r['prompt_hash']==q['prompt_hash']
              and r['protocol_hash']==stable_hash(q['protocol']) and r['execution_status']=='completed'
              and r['prompt_tokens']==q['input_tokens'] and
              len(r['generated_ids'])==r['completion_tokens']<=q['protocol']['maximum'],'Foreign output')
        found[q['cache_key']]=r
    return found


def inventories(cases, results):
    check(len(cases)==len(results) and set(results)=={x['source_key'] for x in cases}, 'Source binding')
    records={}
    for c in cases:
        r=results[c['source_key']]
        inventory=parse_source(c['content'],r['raw'],r['finish_reason']=='eos',c['certainty'])
        records[c['candidate_id']]=dict(inventory,request=c['source_key'],tokens=r['completion_tokens'],
                                        seconds=r['request_elapsed_seconds'],stop=r['finish_reason'])
    check(len(records)==len(cases),'Duplicate candidate')
    return dict(frozen=True,rows=records)


def assertions(case,schema):
    if case['group']=='pilot':
        for cell,record in [('E2/P0',case['history']['C.P0']),('E2/P3',case['history']['C.P3']),
                            ('E0/P3',case['secondary'])]:
            status={'valid_positive':'positive','valid_negative':'miss'}.get(record['status'],'invalid')
            if status in ('positive','miss'):
                check(bool(record['prediction']['relations'])==(status=='positive'),'Detection mismatch')
            yield cell,status,record['prediction']
    else:
        gold=case['gold']
        parent=project_target(gold,projection_maps(schema,'E2','E2','P3','P0'))
        for cell,x in [('E2/P3',gold),('E2/P0',parent)]:
            yield cell,'positive' if x['relations'] else 'no_positive_control',x


def derive(cases,schema,inventory,model_id,tokenizer,stage):
    check(inventory['frozen'] and stage in ('controls_judge','pilot_judge'), 'Missing source freeze')
    pilot=stage=='pilot_judge'
    check(len(cases)==(48 if pilot else 8) and all((x['group']=='pilot')==pilot for x in cases)
          and {x['candidate_id'] for x in cases}==set(inventory['rows']), 'Replaced frame')
    unique={}
    links=[]
    for c in cases:
        cid=c['candidate_id']
        inv=inventory['rows'][cid]
        check(inv['request']==c['source_key'],'Source substitution')
        for cell,status,target in assertions(c,schema):
            row=dict(candidate=cid,condition=cell,corpus=c['corpus'],split=c['split'],status=status,
                     inventory_id=stable_hash(inv),parts={},directions={})
            if status=='positive' and inv['eligible']:
                parts=propositions(target,schema,cell)
                row['parts']=parts
                for kind,body in directions(inv,parts).items():
                    scope=stable_hash([inv['request'],[(r['unit'],r['evidence']) for r in inv['records']]])
                    q=bind(kind,body,model_id,tokenizer,evidence=scope)
                    key=q['cache_key']
                    check(unique.setdefault(key,q)==q, 'Cache collision')
                    row['directions'][kind]=key
            links.append(row)
    check(len(links)==(144 if pilot else 16) and
          sum(r['status']=='positive' for r in links)<=(96 if pilot else 16)
          and len(unique)<=STAGES[stage][0],'Over budget')
    return list(unique.values()),links


def analyse(inventory,links,requests,outputs):
    results={}
    check(set(outputs)=={q['cache_key'] for q in requests}==
          {k for r in links for k in r['directions'].values()},'Lost identity')
    for q in requests:
        k=q['cache_key']
        r=outputs[k]
        results[k]=judge(q['protocol']['kind'],q['body'],r['raw'],r['finish_reason']=='eos')
    data=[]
    for row in links:
        inv=inventory['rows'][row['candidate']]
        check(row['inventory_id']==stable_hash(inv),'Inventory drift')
        if row['status']=='no_positive_control':
            data.append(dict(row,support=None,completeness=None))
            continue
        fwd,rev=[results.get(row['directions'].get(k),{}) for k in ('support','completeness')]
        measured=score(row['candidate'],row['corpus'],row['condition'],row['status'],inv,
                       row['parts'],fwd,rev)
        data.append(dict(row,**measured,forward=fwd,reverse=rev))
    return data


def controls(cases,inventory,data):
    rows=[]
    for c in cases:
        k=c['candidate_id']
        a=[x for x in data if x['candidate']==k]
        inv=inventory['rows'][k]
        check(len(a)==2 and {x['condition'] for x in a}=={'E2/P0','E2/P3'},'Missing control')
        ok=inv['eligible'] and all(x['support'] and x['support']['all']['fraction'] is not None
                                  and x['completeness'] is not None for x in a)
        rows.append(dict(case=k,group=c['group'],terminal=True,usable=bool(ok),status=inv['status'],
                         flags=inv['flags'],N=inv['N'],controls=a,
                         both_zero=bool(ok and all(x['K']==0 for x in a))))
    return rows


def report(cases, data):
    check(len(cases)==48 and len(data)==144,'Full pilot required')
    bycase={x['candidate_id']:x for x in cases}
    cells=defaultdict(list)
    for x in data:
        c=bycase[x['candidate']]
        check(c['corpus']==x['corpus'],'Corpus mismatch')
        cells[x['corpus'],x['condition']].append(x)
    panels={}
    for ds in ('biored','bc8'):
        p0,p3,e0=[cells[ds,k] for k in ('E2/P0','E2/P3','E0/P3')]
        check(len(p0)==len(p3)==len(e0)==24,'Incomplete panel')
        for u,v in zip(p0,p3):
            expected={('positive','positive'):'both',('positive','miss'):'P0_only',
                      ('miss','positive'):'P3_only',('miss','miss'):'neither'}
            check(u['candidate']==v['candidate'] and
                  bycase[u['candidate']]['stratum']==expected[u['status'],v['status']], 'Selection drift')
        panels[ds]=dict(primary=paired(p0,p3),secondary=paired(e0,p3),
                        conditions={x[0]['condition']:summarise(x) for x in (p0,p3,e0)})
    return panels


def blind_review(cases,inventory,data):
    """Diversify selection without disclosing automatic results on the blind sheet."""
    check(len(cases)==48,'Pilot only')
    rng=Random(13)
    candidates=[]
    for c in cases:
        k=c['candidate_id']
        inv=inventory['rows'][k]
        group=[r for r in data if r['candidate']==k]
        tags={c['stratum']}
        if not inv['eligible']:
            tags.add('localisation')
        if any(x['status']=='invalid' for x in group) or not inv['syntax']:
            tags.add('invalid')
        if any(x['completeness']==0 for x in group):
            tags.add('zero')
        if any(x['completeness'] is not None and x['completeness']>0 for x in group):
            tags.add('successful')
        if len({x['completeness'] for x in group if x['condition']!='E0/P3' and x['completeness'] is not None})>1:
            tags.add('disagreement')
        if 'strengthening' in inv['flags'] or any('contradiction' in x['forward'].values() for x in group):
            tags.add('strengthening_review')
        candidates.append((c,group,inv,tags))
    rng.shuffle(candidates)
    picked=[]
    for tag in ['successful','P0_only','disagreement','zero','strengthening_review','localisation','invalid']:
        for entry in candidates:
            if tag in entry[-1] and entry not in picked:
                picked.append(entry)
                break
    picked.extend([x for x in candidates if x not in picked][:12-len(picked)])
    rng.shuffle(picked)
    blind=[]
    key=[]
    for i,(c,group,inv,tags) in enumerate(picked,1):
        blind.append(dict(id=i,original=c['content']['source'],
                          evidence=[s['quotation'] for r in inv['records'] for s in r.get('evidence',[])],
                          targets=[x['mentions'] for x in c['content']['entities']],
                          reviewer_statements=None,correspondence=None,notes=None))
        key.append(dict(id=i,candidate=c['candidate_id'],inventory=inv,results=group,tags=sorted(tags)))
    return blind,key
