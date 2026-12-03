"""Fixed-population conventional evaluation; invalid outputs never become negatives."""
from __future__ import annotations
from collections import Counter,defaultdict

def prf(tp,fp,fn):
    precision=tp/(tp+fp) if tp+fp else 0.0;recall=tp/(tp+fn) if tp+fn else 0.0
    return {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0}

def set_metrics(pairs,labels):
    counts={label:Counter() for label in labels}
    for gold,pred in pairs:
        for label in gold|pred:
            if label not in counts:raise ValueError('Unrecognised evaluation label')
            counts[label]['tp' if label in gold and label in pred else 'fn' if label in gold else 'fp']+=1
    rows={k:prf(v['tp'],v['fp'],v['fn']) for k,v in counts.items()}
    total=Counter()
    for v in counts.values():total.update(v)
    active=[r for r in rows.values() if r['tp']+r['fn']>0]
    return {'micro':prf(total['tp'],total['fp'],total['fn']),'macro_f1_all_permitted':sum(r['f1'] for r in rows.values())/len(rows) if rows else None,
        'macro_f1_gold_supported':sum(r['f1'] for r in active)/len(active) if active else None,'per_label':rows}

def evaluate(gold_rows,prediction_rows,entity_labels,predicate_labels,*,entity_level):
    gold={r['request_id']:r for r in gold_rows};pred={r['request_id']:r for r in prediction_rows}
    if len(gold)!=len(gold_rows) or len(pred)!=len(prediction_rows):raise ValueError('Duplicate request in evaluation')
    if set(pred)-set(gold):raise ValueError('Prediction outside frozen population')
    typing=[];relations=[];existence=[];strict=[];statuses=Counter();entities=defaultdict(list);correct_pair=0;exact_relation=0
    strict_labels=set()
    for rid,r in gold.items():
        p=pred.get(rid,{'status':'missing_prediction','prediction':None});status=p['status'];statuses[status]+=1
        valid=status in ('valid_positive','valid_negative');value=p.get('prediction') if valid else None
        target=r['target']
        if valid:
            from schema_study.design.joint_contract import validate_target
            value=validate_target(value,entity_labels,predicate_labels)
        if value and all(value[k]==target[k] for k in ('entity_a_type','entity_b_type')):correct_pair+=1
        for side in ('a','b'):
            t=target['entity_'+side+'_type'];guess=value['entity_'+side+'_type'] if value else None
            typing.append(({t},{guess} if guess is not None else set()))
            entities[(r['dataset'],r['document_id'],r['entity_'+side+'_id'])].append((t,guess))
        gr=set(target['relations']);pr=set(value['relations']) if value else set();relations.append((gr,pr))
        existence.append(({'relation'} if gr else set(),{'relation'} if pr else set()))
        if value is not None and gr==pr:exact_relation+=1
        gs={(target['entity_a_type'],target['entity_b_type'],p) for p in gr}
        ps={(value['entity_a_type'],value['entity_b_type'],p) for p in pr} if value else set();strict.append((gs,ps));strict_labels.update(gs|ps)
    n=len(gold);entity_pairs=[];consistent=0;eligible_consistency=0;entity_abstention=0
    for values in entities.values():
        truths={t for t,_ in values}
        if len(truths)!=1:raise ValueError('Inconsistent entity reference within condition')
        counts=Counter(v for _,v in values if v is not None);maximal=max(counts.values(),default=0)
        winners=[k for k,v in counts.items() if v==maximal]
        guess=winners[0] if len(winners)==1 else None
        entity_abstention+=guess is None;entity_pairs.append((truths,{guess} if guess is not None else set()))
        if len(values)>1:
            eligible_consistency+=1;consistent+=all(v is not None for _,v in values) and len(counts)==1
    tmetrics=set_metrics(typing,entity_labels);emetrics=set_metrics(entity_pairs,entity_labels)
    return {'population':n,'statuses':dict(statuses),'valid_output_coverage':sum(statuses[x] for x in ('valid_positive','valid_negative'))/n if n else None,
      'entity_argument':None if entity_level=='E0' else {'accuracy':tmetrics['micro']['tp']/(2*n) if n else None,**tmetrics},
      'pair_typing_accuracy':None if entity_level=='E0' or not n else correct_pair/n,
      'document_entity':None if entity_level=='E0' else {'population':len(entities),'abstentions':entity_abstention,'accuracy':emetrics['micro']['tp']/len(entities) if entities else None,**emetrics},
      'within_entity_consistency':None if entity_level=='E0' or not eligible_consistency else consistent/eligible_consistency,
      'consistency_eligible_entities':eligible_consistency,'relation_existence':set_metrics(existence,['relation']),
      'predicates':set_metrics(relations,predicate_labels),'relation_exact_accuracy':exact_relation/n if n else None,
      'strict_typed_assertions':set_metrics(strict,strict_labels)['micro'],
      'failure_policy':'Missing/invalid predictions are abstentions: typing denominators retained; gold positive assertions count as FN. Failure and valid-negative rates remain separate.'}

def rollup_target(target,entity_mapping,predicate_mapping):
    return {'entity_a_type':entity_mapping[target['entity_a_type']], 'entity_b_type':entity_mapping[target['entity_b_type']],
            'relations':sorted({predicate_mapping[p] for p in target['relations']})}

def common_space(schema,target,source_entity,target_entity,source_predicate,target_predicate):
    levels=schema['levels'];eindex={l['level_id']:i for i,l in enumerate(levels)}
    if eindex[target_entity]>eindex[source_entity]:raise ValueError('Cannot infer finer entity categories')
    source=levels[eindex[source_entity]];by_id={c['category_id']:c for c in source['categories']};mapping={c['label']:c['category_id'] for c in source['categories']}
    for i in range(eindex[source_entity],eindex[target_entity],-1):
        cats={c['category_id']:c for c in levels[i]['categories']};mapping={label:cats[cid]['parent_id'] for label,cid in mapping.items()}
    dest={c['category_id']:c['label'] for c in levels[eindex[target_entity]]['categories']};mapping={label:dest[cid] for label,cid in mapping.items()}
    plevels={l['level_id']:l for l in schema['predicate_levels']};pmapping={}
    if int(target_predicate[1:])>int(source_predicate[1:]):raise ValueError('Cannot infer finer predicates')
    for c in plevels[source_predicate]['categories']:
        matches=[d['label'] for d in plevels[target_predicate]['categories'] if set(c['fine_members'])<=set(d['fine_members'])]
        if len(matches)!=1:raise ValueError('Invalid predicate nesting')
        pmapping[c['label']]=matches[0]
    return rollup_target(target,mapping,pmapping)
