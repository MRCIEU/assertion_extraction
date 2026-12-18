"""Measure two distinct fixed inventories with a shared source and paired observations."""
from collections import Counter
from random import Random

from . import statement_analysis as original
from . import paired_semantics as stats
from .finding_protocol import (inventory, stable_hash, check, STAGES, compatible, propositions,
                               questions, bind, parse)

LEVELS={'relation':'R','full':'N'}


def inventories(cases,results):
    check(len(cases)==len(results) and set(results)=={c['source_key'] for c in cases},'Source mismatch')
    rows={}
    for c in cases:
        r=results[c['source_key']]
        inv=inventory(c['content'],r['raw'],r['finish_reason']=='eos',c['certainty'])
        rows[c['candidate_id']]=dict(inv,request=c['source_key'],tokens=r['completion_tokens'],
                                    seconds=r['request_elapsed_seconds'],stop=r['finish_reason'])
    check(len(rows)==len(cases),'Duplicate inventory')
    return dict(frozen=True,rows=rows)


def derive(cases,schema,frozen,model_id,tokenizer,stage):
    check(frozen['frozen'] is True and stage in ('controls_judge','pilot_judge'),'Freeze first')
    pilot=stage=='pilot_judge'
    check(len(cases)==(48 if pilot else 8) and all((x['group']=='pilot')==pilot for x in cases)
          and {c['candidate_id'] for c in cases}==set(frozen['rows']),'Wrong panel')
    unique={}
    links=[]
    for c in cases:
        cid=c['candidate_id']
        inv=frozen['rows'][cid]
        check(inv['request']==c['source_key'],'Foreign evidence')
        for cell,status,target in original.assertions(c,schema):
            check(status!='no_positive_control','Missing positive control')
            row=dict(candidate=cid,corpus=c['corpus'],split=c['split'],condition=cell,status=status,
                     inventory_id=stable_hash(inv),parts={},directions={},matches={})
            if status=='positive' and (inv['R'] or inv['N']):
                parts=propositions(target,schema,cell)
                row['parts']=parts
                row['matches']={rid:[k for k,p in parts.items() if p['kind']=='relation' and
                    compatible(schema,cell.split('/')[1],p['label'],v['distinction'])]
                    for rid,v in inv['relation'].items()} if inv['R'] else {}
                for kind,body in questions(inv,parts).items():
                    q=bind(kind,body,model_id,tokenizer,evidence=row['inventory_id'])
                    key=q['cache_key']
                    check(unique.setdefault(key,q)==q,'Hash collision')
                    row['directions'][kind]=key
            links.append(row)
    check(len(links)==(144 if pilot else 16) and
          sum(r['status']=='positive' for r in links)==(61 if pilot else 16)
          and len(unique)<=STAGES[stage][0],'Wrong task count')
    return list(unique.values()),links


def outcome(inv,row,forward,reverse):
    """Preserve raw votes. A specific incompatible or unsupported claim cannot earn credit."""
    status=row['status']
    parts=row['parts']
    claims={k:forward.get(k,'unassessable') for k in parts}
    relation={k:v for k,v in claims.items() if parts[k]['kind']=='relation'}
    values={}
    reasons={}
    tags=set()
    supported=any(v=='entailment' for v in relation.values())
    if status=='miss':
        tags.add('missed')
    elif not relation or 'unassessable' in relation.values():
        tags.add('unassessable')
    if any(x in ('neutral','contradiction') for x in relation.values()):
        tags.add('unsupported_relationship')
    for level,count in LEVELS.items():
        n=inv[count]
        units=inv[level] if n else {}
        check(n is None or n==len(units)>0,'Denominator loss')
        adjusted={}
        for uid,item in units.items():
            vote=reverse.get(uid,'unknown')
            if status=='positive' and level=='relation':
                matches=row['matches'][uid]
                verification=forward.get(uid,'unassessable')
                if verification!='entailment':
                    vote='unknown'
                    reasons[uid]='unverified_abstraction'
                elif vote=='covered':
                    if not matches:
                        vote='uncovered'
                        reasons[uid]='incompatible'
                    elif not any(claims[k]=='entailment' for k in matches):
                        vote='unknown' if any(claims[k]=='unassessable' for k in matches) else 'uncovered'
                        reasons[uid]='unsupported_or_unavailable'
                if vote=='covered' and item['distinction']!='Any_Relation':
                    tags.add('supported_specific_relationship')
                if supported and item['distinction']!='Any_Relation' and any(
                    parts[k]['label']=='Any_Relation' and v=='entailment' for k,v in relation.items()
                ) and verification=='entailment':
                    tags.add('supported_generalisation')
            if status=='positive' and level=='full' and vote=='covered':
                linked=[rid for rid,rel in inv['relation'].items() if inv['R'] and
                        set(rel['links']) & set(item['links'])]
                if any(not row['matches'][rid] for rid in linked):
                    vote='uncovered'
                    reasons[uid]='cannot_express_required_distinction'
                elif any(not any(claims[p]=='entailment' for p in row['matches'][rid])
                         for rid in linked):
                    vote='unknown' if 'unassessable' in relation.values() else 'uncovered'
                    reasons[uid]='required_relation_unsupported'
                elif not supported:
                    vote='unknown' if 'unassessable' in relation.values() else 'uncovered'
                    reasons[uid]='no_supported_relation'
                else:
                    tags.add('fully_preserved_finding')
            adjusted[uid]=vote
        adapter=dict(eligible=n is not None,N=n,records=[dict(unit=dict(id=k)) for k in units])
        score=stats.score(row['candidate'],row['corpus'],row['condition'],status,adapter,
                          parts,claims,adjusted)
        values[level]=dict(score,inventory_id=row['inventory_id'],judgements=adjusted)
        if status=='positive' and score['completeness'] is None:
            tags.add('unassessable')
    if status=='positive' and values['relation']['K'] and any(
            v['distinction']=='Any_Relation' and values['relation']['judgements'].get(k)=='covered'
            for k,v in inv['relation'].items()):
        tags.add('supported_general_relation')
    return dict(row,levels=values,forward=forward,reverse=reverse,reasons=reasons,tags=sorted(tags),
                support=values['relation']['support'] or values['full']['support'])


def analyse(frozen,links,requests,outputs):
    check(set(outputs)=={q['cache_key'] for q in requests}==
          {k for r in links for k in r['directions'].values()},'Lost judgement')
    votes={}
    for q in requests:
        key=q['cache_key']
        r=outputs[key]
        votes[key]=parse(q,r['raw'],r['finish_reason']=='eos')
    result=[]
    for row in links:
        inv=frozen['rows'][row['candidate']]
        check(row['inventory_id']==stable_hash(inv),'Different inventory')
        (f,ok),(r,good)=[votes.get(row['directions'].get(k),({},False)) for k in ('support','completeness')]
        result.append(dict(outcome(inv,row,f,r),parseable=ok and good))
    return result


def controls(cases,frozen,data):
    result=[]
    for c in cases:
        k=c['candidate_id']
        inv=frozen['rows'][k]
        positions=[x for x in data if x['candidate']==k]
        check(len(positions)==2 and {x['condition'] for x in positions}=={'E2/P0','E2/P3'},'Lost pair')
        usable=bool(inv['syntax'] and inv['R'] and inv['N'] and all(x['parseable'] and
            x['support']['all']['fraction'] is not None and
            all(x['levels'][level]['completeness'] is not None for level in LEVELS)
            for x in positions))
        result.append(dict(case=k,role=c['role'],group=c['group'],terminal=True,usable=usable,
            flags=inv['flags'],R=inv['R'],N=inv['N'],controls=positions,
            both_zero=usable and all(x['levels']['relation']['K']==0 for x in positions),
            full_zero=usable and all(x['levels']['full']['K']==0 for x in positions)))
    return result


def release(diag,panel,checks,costs):
    gate=stats.release(diag,panel,checks,costs)
    gate['checks']['nonzero_relation']=gate['checks'].pop('nonzero')
    gate['checks']['polarity']=gate['flags']['negation_or_polarity']<2
    gate['checks']['specificity']=gate['flags']['specificity_mismatch']<2
    gate['checks']['intact_pairs']=all(not c['usable'] or (c['R'] and c['N'] and
          len(c['controls'])==2 and all(x['parseable'] for x in c['controls'])) for c in panel)
    gate['passed']=all(gate['checks'].values())
    gate['full_zero_pairs']=sum(c['full_zero'] for c in panel)
    if gate['usable'] and not gate['checks']['nonzero_relation']:
        gate['hold']='Audit implementation and evaluator. Require scientific decision if unexplained.'
    return gate


def patterns(rows):
    counts=Counter()
    for row in rows:
        if row['status']!='positive':
            continue
        r,f=[row['levels'][k]['completeness'] for k in LEVELS]
        s=row['support']['relation']['fraction'] if row['support'] else None
        if r is not None and f is not None:
            counts['paired']+=1
            counts['relation_positive_full_zero']+=int(r>0 and f==0)
            counts['both_zero']+=int(r==f==0)
        if s is not None and f is not None:
            counts['support_and_full']+=1
            counts['support_positive_full_zero']+=int(s>0 and f==0)
    return dict(counts)


def report(cases,results):
    check(len({x['candidate_id'] for x in cases})==48,'Repeated candidate')
    ans={k:original.report(cases,[r['levels'][k] for r in results]) for k in LEVELS}
    for ds in ('biored','bc8'):
        for cell in ('E2/P0','E2/P3','E0/P3'):
            rows=[r for r in results if r['corpus']==ds and r['condition']==cell]
            ans.setdefault('cross_tabs',{}).setdefault(ds,{})[cell]=dict(
                patterns=patterns(rows),tags=Counter(k for r in rows for k in r['tags']),
                eligible=Counter(k for r in rows for k in LEVELS if r['levels'][k]['N'] is not None),
                source_support=Counter(v for r in rows for k,v in r['forward'].items() if k.startswith('r')))
    for level in LEVELS:
        for ds,p in ans[level].items():
            for comparison in ('primary','secondary'):
                groups=p[comparison]
                p[comparison+'_retention']={k:dict(known=v['left']['known_denominator'],
                    left=v['left']['confirmed_retained'],right=v['right']['confirmed_retained'],
                    difference_bounds=v['difference_bounds']) for k,v in groups.items()}
    return ans


def blind_review(cases,frozen,results):
    """Seeded, diversified review with answers and selection criteria kept private."""
    rng=Random(13)
    pool=[]
    for c in cases:
        rows=[r for r in results if r['candidate']==c['candidate_id']]
        inv=frozen['rows'][c['candidate_id']]
        tags={c['stratum'],*(x for r in rows for x in r['tags'])}
        if patterns(rows).get('relation_positive_full_zero'):
            tags.add('floor')
        if any((r['levels']['relation']['completeness'] or 0)>0 for r in rows):
            tags.add('success')
        if any(len({r['levels'][k]['completeness'] for r in rows if r['condition']!='E0/P3'})>1
               for k in LEVELS):
            tags.add('difference')
        if not inv['R'] or not inv['N']:
            tags.add('source')
        if any(x in inv['flags'] for x in ('strengthening','association_to_cause')) or any(
                'contradiction' in r['forward'].values() for r in rows):
            tags.add('strengthening')
        pool.append((c,rows,inv,tags))
    rng.shuffle(pool)
    chosen=[]
    for k in ('success','supported_generalisation','supported_specific_relationship','floor','difference',
              'P0_only','strengthening','source','unassessable'):
        match=next((p for p in pool if k in p[-1] and p not in chosen),None)
        if match:
            chosen.append(match)
    chosen.extend([p for p in pool if p not in chosen][:12-len(chosen)])
    rng.shuffle(chosen)
    blind=[]
    key=[]
    for i,(c,rows,inv,tags) in enumerate(chosen,1):
        blind.append(dict(id=i,original=c['content']['source'],targets=[e['mentions'] for e in c['content']['entities']],
                          evidence=[s['quotation'] for r in inv['records'] for s in r.get('evidence',[])],
                          reviewer_findings=None,reviewer_relations=None,correspondence=None,notes=None))
        key.append(dict(id=i,candidate=c['candidate_id'],inventory=inv,results=rows,tags=sorted(tags)))
    return blind,key
