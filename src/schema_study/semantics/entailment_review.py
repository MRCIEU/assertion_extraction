"""Blinded, reproducible review sampling for provisional bidirectional NLI."""
from collections import defaultdict
from schema_study.semantics.semantic_evaluation import stable_hash

PROTOCOL={'version':'provisional-entailment-human-review-v1','seed':13,'target_pairs':120,
 'strata':['corpus','direction','granularity_contrast','relationship_category'],
 'selection':'hash ranking without replacement; proportional remainder after stratum coverage',
 'blind':['extraction_approach','schema_identity','automatic_label','automatic_probabilities'],
 'judgements':['entailment','neutral','contradiction','unavailable'],
 'automatic_scores':'provisional; preserve raw three-class probabilities',
 'source_denominator':'fixed across conditions; absent assertion differs from missing execution',
 'sentinels':'original sanity failures retained separately, not probability-sample estimates'}


def sample_pairs(rows,budget=120):
    if len({r['pair_id'] for r in rows})!=len(rows):raise ValueError('Duplicate semantic pair')
    pools=defaultdict(list)
    for r in rows:
        if r['direction'] not in ('forward_support','reverse_completeness'):raise ValueError('Unknown entailment direction')
        pools[tuple(r[k] for k in PROTOCOL['strata'])].append(r)
    if len(pools)>budget:raise ValueError('Review budget cannot cover fixed strata; do not silently merge')
    target=min(budget,len(rows));n={k:1 for k in pools}
    while sum(n.values())<target:
        k=max((k for k in pools if n[k]<len(pools[k])),key=lambda k:((len(pools[k])-n[k])/len(rows),stable_hash(k)))
        n[k]+=1
    selected=[];key=[]
    for stratum,pool in sorted(pools.items()):
        chosen=sorted(pool,key=lambda r:stable_hash([13,PROTOCOL['version'],r['pair_id']]))[:n[stratum]]
        for row in chosen:
            blind_id=stable_hash([PROTOCOL['version'],row['pair_id']])
            selected.append({'review_id':blind_id,'premise':row['premise'],'hypothesis':row['hypothesis'],'human_judgement':None,'human_comment':None})
            key.append({'review_id':blind_id,'pair_id':row['pair_id'],'stratum':stratum,'N':len(pool),'n':n[stratum],'inclusion_probability':n[stratum]/len(pool)})
    return {'protocol':PROTOCOL,'frame_sha256':stable_hash(sorted(r['pair_id'] for r in rows)),'review':selected,'private_sampling_key':key,'human_review_completed':False}
