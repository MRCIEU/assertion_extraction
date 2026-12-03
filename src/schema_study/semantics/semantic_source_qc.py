"""Small source-only human QC with honest automatic versus human provenance."""
from collections import defaultdict
import re
from schema_study.semantics.semantic_evaluation import stable_hash

QC_PROTOCOL={'version':'semantic-source-qc/1','localisation_cases':40,'decomposition_cases':40,
 'reference_random_per_corpus':10,'reference_feature_coverage_cases':20,
 'selection':'source/reference features only; no extraction predictions or condition performance',
 'features':['native_types','native_predicates','entity_pair','negation','epistemic_qualification','conditional','source_length','title_abstract'],
 'estimated_minutes':200,'review_window_hours':[3,4],
 'review_scope':'source fidelity, exhaustive relevant findings, atomicity, qualifiers, entity masking and duplicates',
 'systematic_error':'stop affected scope; document source-only correction and new version before refreezing',
 'individual_auto_acceptance':'structural plus sampled-QC protocol; never individually human validated',
 'unannotated_positive_extension':'at most 10 additional source-only cases after union frame exists; 50 extra minutes',
 'no_exhaustive_manual_annotation':True}


def source_features(c):
    text=c['source_text'];low=text.lower()
    features={'type:'+c['native_a'],'type:'+c['native_b'],'pair:'+'/'.join(sorted((c['native_a'],c['native_b']))),
              'corpus:'+c['dataset'],'length:'+('long' if len(text)>=2000 else 'short')}
    features|={'predicate:'+p for p in c['gold_fine_relations']}
    for name,pattern in [('negation',r'\b(no|not|neither|without|failed)\b'),
                         ('epistemic',r'\b(may|might|could|suggest|suggests|possible|possibly|likely)\b'),
                         ('conditional',r'\b(if|only|after|under|when)\b')]:
        features.add(name+':'+str(bool(re.search(pattern,low))))
    features.add('source_sections:'+str(c['title_char_end']>0) if 'title_char_end' in c else 'source_sections:unknown')
    return features


def select_source_review(candidates):
    pools=defaultdict(list)
    for c in candidates:
        if (c['dataset'],c['split']) not in {('biored','test'),('bc8','bc8')} or not c['gold_fine_relations']:raise ValueError('Reference-positive final source frame required')
        pools[c['dataset']].append(c)
    if len({c['candidate_id'] for c in candidates})!=len(candidates):raise ValueError('Duplicate QC candidate')
    chosen=[]
    rank=lambda c:stable_hash([13,QC_PROTOCOL['version'],c['candidate_id']])
    for corpus,pool in sorted(pools.items()):chosen.extend(sorted(pool,key=rank)[:10])
    selected={c['candidate_id'] for c in chosen}
    available=set().union(*(source_features(c) for c in candidates)) if candidates else set()
    covered=set().union(*(source_features(c) for c in chosen)) if chosen else set()
    remaining=sorted([c for c in candidates if c['candidate_id'] not in selected],key=rank)
    while remaining and len(chosen)<40:
        best=max(remaining,key=lambda c:len(source_features(c)-covered))
        chosen.append(best);remaining.remove(best);covered|=source_features(best)
    return {'protocol':QC_PROTOCOL,'candidate_ids':[c['candidate_id'] for c in chosen],
            'source_frame_hash':stable_hash(sorted((c['candidate_id'],stable_hash(c['source_text'])) for c in candidates)),
            'covered_features':sorted(covered),'uncovered_features':sorted(available-covered),
            'sample_is_population_accuracy_estimate':False,'human_review_completed':False,
            'decomposition_selection':'from complete source findings of these pairs, stable hash rank; feature coverage then up to 40; unavailable counts retained'}


def freeze_after_sampled_qc(parsed_population,*,receipt):
    """Population protocol acceptance, without inventing per-atom human review."""
    keys=[p['decomposition_key'] for p in parsed_population]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate decomposition')
    population_hash=stable_hash(sorted((p['decomposition_key'],stable_hash(p)) for p in parsed_population))
    if receipt.get('protocol_hash')!=stable_hash(QC_PROTOCOL) or receipt.get('population_hash')!=population_hash:
        raise ValueError('QC receipt belongs to another population/protocol')
    if not receipt.get('reviewer') or receipt.get('source_only') is not True or receipt.get('sample_review_passed') is not True or receipt.get('systematic_failure') is not False:
        raise ValueError('Accepted source-only sampled review required')
    expected=set(receipt.get('preselected_decomposition_keys',[]));reviewed=set(receipt.get('reviewed_decomposition_keys',[]))
    if not expected or expected!=reviewed or not expected<=set(keys) or len(expected)>40:
        raise ValueError('Incomplete pre-specified QC sample')
    if receipt.get('preselected_count')!=len(expected) or receipt.get('preselected_keys_hash')!=stable_hash(sorted(expected)):
        raise ValueError('Pre-specified sample manifest differs')
    if len(expected)<min(40,len(keys)) and not receipt.get('source_availability_shortfall_reason'):
        raise ValueError('Document unavailable source cases; do not silently shrink or auto-expand review')
    result=[]
    for p in parsed_population:
        individual=p['decomposition_key'] in reviewed
        reason=None
        if p['status']!='complete' or not p.get('atoms'):reason='unavailable_or_incomplete_source'
        elif any(a.get('semantic_duplicate_review_required') for a in p['atoms']):reason='nonexact_duplicate_needs_targeted_review'
        if reason:
            result.append({**p,'status':'unassessable','denominator':None,'reason':reason});continue
        atoms=[a for a in p['atoms'] if a['representative']==a['id']]
        provenance={'protocol_hash':stable_hash(QC_PROTOCOL),'receipt_hash':stable_hash(receipt),
                    'source_only_sample_qc_passed':True,'individually_human_reviewed':individual,
                    'acceptance_basis':'individual_source_review' if individual else 'automated_structure_plus_sampled_source_QC'}
        fixed={**p,'status':'frozen','atoms':atoms,'all_atom_occurrences':p['atoms'],'denominator':len(atoms),'review':provenance}
        fixed['reference_hash']=stable_hash(fixed);result.append(fixed)
    return result
