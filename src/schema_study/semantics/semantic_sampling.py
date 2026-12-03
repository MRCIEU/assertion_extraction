"""Pre-specified matched semantic samples; no prediction performance selection."""
from collections import defaultdict
import math
from schema_study.semantics.semantic_evaluation import stable_hash

PROTOCOL={'version':'semantic-stratified-sampling/2','seed':13,'reference_per_corpus':1000,
 'predicted_unannotated_per_corpus':250,'reference_strata':'exact sorted native predicate set x native entity-pair types',
 'predicted_strata':'native entity-pair types only; never predicted predicate or condition scores',
 'allocation':'minimum four per nonempty stratum then square-root remaining size allocation',
 'selection':'hash pseudo-random ranking within stratum; without replacement',
 'matching':'same selected candidates for all 24 E/P conditions and both settings',
 'cluster':'dataset/document_id retained; downstream uncertainty uses document clusters',
 'estimand':'reference-positive and unannotated observed-positive frames reported separately',
 'estimation':'HT totals and Hajek ratio; no unweighted sample-to-population generalisation'}


def _key(c,frame):
    pair=tuple(sorted((c['native_a'],c['native_b'])))
    return (tuple(sorted(set(c['gold_fine_relations']))),pair) if frame=='reference_positive' else (pair,)


def stratified_sample(candidates,*,frame='reference_positive',budget=None):
    if frame not in {'reference_positive','unannotated_observed_positive'}:raise ValueError('Unknown sampling frame')
    budget=budget if budget is not None else PROTOCOL['reference_per_corpus' if frame=='reference_positive' else 'predicted_unannotated_per_corpus']
    if type(budget) is not int or budget<=0:raise ValueError('Invalid sample budget')
    if len({c['candidate_id'] for c in candidates})!=len(candidates):raise ValueError('Duplicate frame candidates')
    groups=defaultdict(lambda:defaultdict(list))
    for c in candidates:
        if (c['dataset'],c['split']) not in {('biored','test'),('bc8','bc8')}:raise ValueError('Final population only; no training data')
        if bool(c['gold_fine_relations'])!=(frame=='reference_positive'):raise ValueError('Incorrect frame annotation status')
        groups[c['dataset']][_key(c,frame)].append(c)
    selected=[];strata=[]
    for corpus,pools in sorted(groups.items()):
        keys=sorted(pools);target=min(budget,sum(len(v) for v in pools.values()))
        counts={k:min(4,len(pools[k])) for k in keys}
        if sum(counts.values())>target:raise ValueError('Budget cannot cover predefined stratum minima; explicit revision needed')
        # Deterministic proportional allocation of remaining capacity; no outcomes.
        remaining=target-sum(counts.values())
        while remaining:
            active=[k for k in keys if counts[k]<len(pools[k])]
            weights={k:math.sqrt(len(pools[k])-counts[k]) for k in active};total=sum(weights.values())
            shares={k:remaining*weights[k]/total for k in active}
            increments={k:min(len(pools[k])-counts[k],int(shares[k])) for k in active}
            if not sum(increments.values()):increments[max(active,key=lambda k:(shares[k],stable_hash(k)))]=1
            for k,n in increments.items():counts[k]+=n;remaining-=n
        for k in keys:
            pool=pools[k];n=counts[k];N=len(pool);sid=stable_hash([PROTOCOL,corpus,frame,k])
            ranked=sorted(pool,key=lambda c:(stable_hash([13,PROTOCOL['version'],corpus,frame,k,c['candidate_id']]),c['candidate_id']))
            strata.append({'corpus':corpus,'stratum':k,'stratum_id':sid,'population':N,'sample':n,'inclusion_probability':n/N})
            for c in ranked[:n]:selected.append({'candidate_id':c['candidate_id'],'corpus':corpus,
                'document_cluster':[corpus,str(c['document_id'])],'stratum_id':sid,'inclusion_probability':n/N,
                'sampling_weight':N/n,'frame':frame})
    return {'protocol':PROTOCOL,'frame':frame,'population_hash':stable_hash(sorted(c['candidate_id'] for c in candidates)),
            'sample_hash':stable_hash(selected),'selected':selected,'strata':strata,'matched_across_conditions':True,
            'formal_predictions_examined':frame!='reference_positive','full_population':len(selected)==len(candidates)}


def unannotated_positive_frame(candidates,slots,predictions):
    """Use the union of observed positives, after every predeclared slot has a terminal record."""
    slots=set(slots)
    if len(slots)!=48:raise ValueError('The full 24-condition/two-setting slot set is required')
    index={c['candidate_id']:c for c in candidates};seen=set();positive=set();uncertain=set()
    if len(index)!=len(candidates):raise ValueError('Duplicate frame candidate')
    terminal={'valid_positive','valid_negative','parse_failure','invalid_label_or_shape','runtime_failure','incomplete_output','missing_prediction'}
    for r in predictions:
        key=(r['candidate_id'],r['slot'])
        if key in seen or r['candidate_id'] not in index or r['slot'] not in slots or r['status'] not in terminal:raise ValueError('Foreign/duplicate/unresolved prediction slot')
        seen.add(key)
        if r['status']=='valid_positive':positive.add(r['candidate_id'])
        elif r['status'] not in {'valid_negative'}:uncertain.add(r['candidate_id'])
    if len(seen)!=len(candidates)*len(slots):raise ValueError('Explicit missing terminal statuses required; partial frame cannot freeze')
    frame=[c for cid,c in index.items() if cid in positive and not c['gold_fine_relations']]
    return {'candidates':frame,'frame_rule':PROTOCOL['predicted_strata'],
            'unresolved_no_observed_positive_ids':sorted(uncertain-positive),
            'scope':'observed predicted-positive union, not latent positives or gold negatives',
            'performance_values_used':False}


def unannotated_positive_frame72(candidates, matrix_binding, predictions, *, final=False):
    """Three-group continuation; preserve the historical 48-slot protocol above."""
    from schema_study.semantics.evaluation_population import observed_positive_union
    return observed_positive_union(candidates, matrix_binding, predictions, final=final)
