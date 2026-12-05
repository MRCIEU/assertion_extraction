"""Non-neural reference-partition analysis for a frozen document sample.

Entity entropy samples candidate argument occurrences. Predicate entropy has
two separate denominators: candidate label sets (including the empty set),
and positive native-label incidences. Coarsening deduplicates the former but
never changes the incidence denominator of the latter.
"""
from collections import Counter, defaultdict
from itertools import combinations
from schema_study.representation.partition_measures import entropy_bits


def collapse_statistics(fine, coarse):
    fine,coarse=list(fine),list(coarse)
    if len(fine)!=len(coarse):raise ValueError('Different populations')
    mapping=defaultdict(set)
    for a,b in zip(fine,coarse):mapping[a].add(b)
    if any(len(v)!=1 for v in mapping.values()):raise ValueError('Not a partition projection')
    fc,cc=Counter(fine),Counter(coarse)
    children=Counter(next(iter(v)) for v in mapping.values())
    choose=lambda n:n*(n-1)//2
    all_distinct=choose(len(fine))-sum(choose(n) for n in fc.values())
    lost=sum(choose(n) for n in cc.values())-sum(choose(n) for n in fc.values())
    merged=sum(choose(n) for n in children.values())
    return {'observations':len(fine),'fine_observed_categories':len(fc),'coarse_observed_categories':len(cc),
            'merged_category_pairs':merged,'distinct_category_pairs':choose(len(fc)),
            'category_pair_collapse_fraction':merged/choose(len(fc)) if len(fc)>1 else None,
            'merged_observation_pairs':lost,'previously_distinct_observation_pairs':all_distinct,
            'observation_pair_collapse_fraction':lost/all_distinct if all_distinct else None,
            'entropy_loss_bits':entropy_bits(fc)-entropy_bits(cc) if fc else None}


def describe_population(rows, projections, schema):
    entities={l['level_id']:l['categories'] for l in schema['levels']}
    predicates={l['level_id']:l['categories'] for l in schema['predicate_levels']}
    em={e:[label for row in rows for label in projections[row['candidate_id']][e]] for e in entities}
    pm={p:{fine:c['label'] for c in cats for fine in c['fine_members']} for p,cats in predicates.items()}
    sets={p:[tuple(sorted({m[x] for x in row['relations']})) for row in rows] for p,m in pm.items()}
    incidences={p:[m[x] for row in rows for x in row['relations']] for p,m in pm.items()}
    result={'candidates':len(rows),'documents':len({r['document_id'] for r in rows}),
            'positive_candidates':sum(bool(r['relations']) for r in rows),
            'negative_candidates':sum(not r['relations'] for r in rows),
            'positive_native_label_incidences':len(incidences['P3']),
            'entities':{},'predicates':{},'transitions':{},'combinations':{}}
    for e,cats in entities.items():
        counts=Counter(em[e]);known={c['label'] for c in cats}
        if set(counts)-known:raise ValueError('Unmapped entity category')
        h=entropy_bits(counts);ref=entropy_bits(Counter(em['E5']))
        residual=sum(counts[c['label']] for c in cats if c.get('residual'))
        result['entities'][e]={'vocabulary':len(cats),'observed':len(counts),'unexposed':len(cats)-len(counts),
            'counting_unit':'candidate argument occurrence','denominator':len(em[e]),'entropy_bits':h,
            'retained_entropy':h/ref if ref else None,'mapping_coverage':1.0 if em[e] else None,
            'residual_occurrences':residual,'residual_fraction':residual/len(em[e]) if em[e] else None,
            'counts':{c['label']:counts[c['label']] for c in cats}}
    for p,cats in predicates.items():
        counts=Counter(incidences[p]);h=entropy_bits(counts);ref=entropy_bits(Counter(incidences['P3']))
        hs=entropy_bits(Counter(sets[p]));refs=entropy_bits(Counter(sets['P3']))
        result['predicates'][p]={'vocabulary':len(cats),'observed':len(counts),'unexposed':len(cats)-len(counts),
            'positive_incidence_denominator':len(incidences[p]),'positive_incidence_entropy_bits':h,
            'positive_incidence_retained_entropy':h/ref if ref else None,'candidate_set_denominator':len(rows),
            'candidate_set_entropy_bits':hs,'candidate_set_retained_entropy':hs/refs if refs else None,
            'projected_assertions':sum(len(s) for s in sets[p]),'counts':{c['label']:counts[c['label']] for c in cats}}
    for kind,series in [('entity',em),('predicate_incidence',incidences),('predicate_set',sets)]:
        for coarse,fine in combinations(series,2):
            result['transitions'][kind+':'+fine+'>'+coarse]=collapse_statistics(series[fine],series[coarse])
    native=[(*projections[r['candidate_id']]['E5'],pm['P3'][rel]) for r in rows for rel in r['relations']]
    for e in entities:
        for p in predicates:
            projected=[(*projections[r['candidate_id']][e],pm[p][rel]) for r in rows for rel in r['relations']]
            result['combinations'][e+'/'+p]=collapse_statistics(native,projected)
    # Keep fixed entity identities separate from type-category combinations.
    identity_counts={}
    for p,m in pm.items():
        raw={(tuple(sorted((r['entity_a_id'],r['entity_b_id']))),rel) for r in rows for rel in r['relations']}
        mapped={(pair,m[rel]) for pair,rel in raw}
        identity_counts[p]={'native_distinct_identity_predicate_pairs':len(raw),'projected_distinct_identity_predicate_pairs':len(mapped),'merged':len(raw)-len(mapped)}
    result['fixed_entity_identity_comparability']=identity_counts
    return result


def interpolate_nf4(input_tokens, anchors):
    """Piecewise linear planning interpolation; never a measured throughput."""
    points=sorted(anchors)
    if input_tokens<=points[0][0]:return points[0][1]
    for (x,y),(xx,yy) in zip(points,points[1:]):
        if input_tokens<=xx:return y+(yy-y)*(input_tokens-x)/(xx-x)
    x,y=points[-1];xx,yy=points[-2]
    return y+max(0,(y-yy)/(x-xx))*(input_tokens-x)


def bootstrap_document_retention(document_counts, *, repeats=2000, seed=13):
    """Paired document bootstrap for a descriptive coarse/fine entropy ratio.

    Each document supplies two Counters on the same argument population.
    Percentiles are conditional sample uncertainty, not training variability.
    """
    import random
    if not document_counts or repeats<2:raise ValueError('Empty or insufficient bootstrap')
    rng=random.Random(seed);values=[];n=len(document_counts)
    for _ in range(repeats):
        coarse,fine=Counter(),Counter()
        for index in rng.choices(range(n),k=n):
            left,right=document_counts[index];coarse.update(left);fine.update(right)
        h=entropy_bits(fine)
        if h:values.append(entropy_bits(coarse)/h)
    values.sort()
    return {'documents':n,'repeats':repeats,'seed':seed,'valid_replicates':len(values),
            'percentile_95':None if not values else [values[round((len(values)-1)*q)] for q in [.025,.975]],
            'interpretation':'conditional document-resampling uncertainty; not training-seed variation or a confirmatory population claim'}
