"""Directional semantic observations. Do not infer eligibility from label accuracy."""
from collections import Counter, defaultdict
import math
from schema_study.semantics.semantic_evaluation import (
    atomic_recall_plan, nli_request, nli_result, stable_hash, NLI_PROTOCOL)
from schema_study.semantics.source_adapters import mask_explicit_mentions
from schema_study.semantics.deterministic_source import occurrences
from .pilot import check


def contexts(source, finding):
    """Preserve exact finding scope. Never add intervening unselected sentences."""
    spans = source['sentences']
    ids = finding['sentence_ids']
    check(ids and ids==sorted(set(ids)) and all(type(i) is int and 0<=i<len(spans) for i in ids),
          'Unbound finding scope')
    chosen = [spans[i] for i in ids]
    check(finding['spans']==[[s['start'],s['end']] for s in chosen] and
          finding['quotations']==[s['quotation'] for s in chosen], 'Foreign source scope')
    text = source['source']
    for s in chosen:
        check(s['quotation']==text[s['start']:s['end']], 'Unverified quotation')
    start,end=chosen[0]['start'],chosen[-1]['end']
    if ids!=list(range(ids[0],ids[-1]+1)):
        return None,None,'noncontiguous_scope_requires_review'
    raw=text[start:end]
    matches=[]
    for entity in source['entities']:
        for m in entity['mentions']:
            if m['end']<=start or m['start']>=end:
                continue
            if not start<=m['start']<m['end']<=end or text[m['start']:m['end']]!=m['text']:
                return raw,None,'unverified_span'
            matches.append(dict(alias=entity['role'].upper(),start=m['start']-start,
                                end=m['end']-start,text=m['text']))
    if {m['alias'] for m in matches}!={'A','B'}:
        return raw,None,'both_target_spans_required'
    verified={(m['start'],m['end']) for m in matches}
    if any(span not in verified for e in source['entities'] for m in e['mentions']
           for span in occurrences(raw,m['text'],entity=True)):
        return raw,None,'unverified_repeated_surface'
    try:
        masked=mask_explicit_mentions(raw,matches)['masked_text']
    except ValueError:
        return raw,None,'ambiguous_overlap'
    return raw,masked,None


def plan_finding(source, finding, view, *, eligible):
    """One occurrence per finding and proposition or atom. A named diagnostic cannot fill a mask."""
    check(eligible is True and finding['atoms'] and view['named']['status']=='verbalised',
          'Require eligible fixed source and positive assertion')
    raw,masked,reason=contexts(source,finding)
    fid=finding['finding_id']
    atoms=[]
    seen=set()
    for a in finding['atoms']:
        check(set(a['sentence_ids'])<=set(finding['sentence_ids']) and a['source_available'],
              'Source scope unavailable')
        key=stable_hash([fid,a['component'],a['text'],sorted(a['sentence_ids'])])
        check(key not in seen, 'Repeated source atom requires resolution')
        seen.add(key)
        entity_mask=a['masked']
        if entity_mask['status']=='available':
            spans=a.get('entity_mentions',[])
            check(mask_explicit_mentions(a['text'],spans)['masked_text']==entity_mask['masked_text'],
                  'Unverified atom mask')
            verified={(m['alias'],m['start'],m['end']) for m in spans}
            if any((e['role'].upper(),start,end) not in verified
                   for e in source['entities'] for mention in e['mentions']
                   for start,end in occurrences(a['text'],mention['text'],entity=True)):
                entity_mask=dict(status='unavailable',reason='residual_target_surface')
        # The renderer uses Entity A/B, while exact masks use <ENTITY_A/B>.
        # Keep both conventions explicit to avoid changing the frozen templates.
        atoms.append(dict(atom_id=a.get('atom_id',key),text=a['text'],component=a['component'],
                          masked_text=entity_mask['masked_text'] if entity_mask['status']=='available' else None))
    check(len({a['atom_id'] for a in atoms})==len(atoms),'Repeated atom identity')
    ref=dict(status='frozen',atoms=atoms,reference_hash=stable_hash(atoms),denominator=len(atoms))
    reverse=atomic_recall_plan(ref,view['named'],view['masked'])
    result=[]
    for a in reverse['pairs']:
        for variant,key in [('masked','primary_request'),('named','recoverability_diagnostic_request')]:
            result.append(dict(finding=fid,unit=a['atom_id'],component=a['component'],direction='completeness',
                               variant=variant,request=a[key],reason=None if a[key] else 'mask_unavailable'))
    masked_parts=[r for r in view['masked']['category_statements'] if r['include_in_source_nli']]
    masked_parts.extend(view['masked']['relations'])
    seen=set()
    check(len(view['propositions'])==len(masked_parts),'Mask alignment differs')
    for named,hidden in zip(view['propositions'],masked_parts):
        k=stable_hash([named['component'],named['text']])
        if k in seen:
            continue
        seen.add(k)
        for variant,src,proposition in [('masked',masked,hidden),('named',raw,named)]:
            result.append(dict(finding=fid,unit=named['atom_id'],component=named['component'],
                               direction='support',variant=variant,
                               request=nli_request(src,proposition['text']) if src else None,
                               reason=None if src else reason))
    return result


def unique_requests(observations):
    result={}
    for row in observations:
        r=row['request']
        if r is not None:
            check(r==nli_request(r['premise'],r['hypothesis']),'NLI protocol or content changed')
            result[r['cache_key']]=r
    return result


def describe(observations, results):
    """Return raw scores, component numerators and eligible denominators for a single condition."""
    expected=unique_requests(observations)
    bykey=defaultdict(Counter)
    seen=set()
    judgments=[]
    for row in observations:
        key=(row['finding'],row['direction'],row['variant'])
        check((*key,row['unit']) not in seen,'Duplicate observation')
        seen.add((*key,row['unit']))
        r=row['request']
        score=results.get(r['cache_key']) if r else None
        decision=None
        if score:
            check(score['cache_key'] in expected and score['cache_key']==r['cache_key'],'Foreign measurement')
            if score['status']=='assessable':
                decision=nli_result({k:score[k] for k in NLI_PROTOCOL['labels']})['label']
                check(score.get('label',decision)==decision,'Contradictory score label')
        judgments.append(dict(**row,result=score,label=decision))
        for c in ('all',row['component']):
            bykey[(*key,c)][decision or 'unavailable']+=1
    records=[]
    for (f,d,v,c),count in bykey.items():
        n=sum(count.values())
        evaluated=n-count['unavailable']
        records.append(dict(finding=f,direction=d,variant=v,component=c,counts=dict(count),
            eligible=n,evaluable=evaluated,entailed=count['entailment'],coverage=evaluated/n,
            evaluable_ratio=count['entailment']/evaluated if evaluated else None,
            complete_case_ratio=count['entailment']/n if evaluated==n else None))
    return judgments,records


def coverage(rows, *, design):
    """One dataset and condition. A predeclared methodological pilot is descriptive only."""
    check(design in ('reference','balanced_pilot'), 'Unknown design')
    seen=set()
    candidates={}
    strata=set()
    num=den=uncertain=conditional_num=conditional_den=conditional_unknown=0.
    unknown_sources=unknown_detected=0
    for r in rows:
        strata.add((r['corpus'],r['condition']))
        cid=r['candidate']
        key=(cid,r['finding'])
        check(key not in seen and len(strata)==1,'Repeated finding or mixed estimands')
        seen.add(key)
        w=1. if design=='balanced_pilot' else r['weight']
        check(math.isfinite(w) and w>0 and r['status'] in ('positive','miss','invalid','missing'),
              'Invalid candidate weight or status')
        check(candidates.setdefault(cid,(w,r['status']))==(w,r['status']),'Changing candidate weight or status')
        n,k,u=r['N'],r['K'],r['unknown']
        if n is None:
            check(k is None and u is None,'Unknown source cannot carry a count')
            unknown_sources+=1
            unknown_detected+=r['status']=='positive'
            continue
        check(type(n) is int and n>0,'Invalid atom denominator')
        if r['status']=='miss':
            check(k in (None,0) and u in (None,0),'A valid miss retains no atoms')
            k=u=0
        elif r['status'] in ('missing','invalid'):
            check(k is None and u in (None,n),'Invalid prediction must remain missing')
            k,u=0,n
        check(type(k) is int and type(u) is int and min(k,u)>=0 and k+u<=n,'Inconsistent atom counts')
        num+=w*k
        den+=w*n
        uncertain+=w*u
        if r['status']=='positive':
            conditional_num+=w*k
            conditional_den+=w*n
            conditional_unknown+=w*u
    return dict(design=design,population_estimand=design=='reference',known_denominator=den,
        confirmed_retained=num,unknown_atoms=uncertain,unknown_sources=unknown_sources,
        known_bounds=[num/den,(num+uncertain)/den] if den else None,
        overall=num/den if den and not unknown_sources and not uncertain else None,
        conditional_completeness=conditional_num/conditional_den if conditional_den and
            not conditional_unknown and not unknown_detected else None)
