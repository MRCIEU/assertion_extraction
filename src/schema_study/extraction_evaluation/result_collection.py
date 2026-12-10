"""Complete-population scientific reports over accepted predictions; no models."""
from collections import Counter

from schema_study.extraction_evaluation.joint_scoring import (
    VALID, evaluate_condition, example_id, normalise_prediction, prf,
    set_metrics, vocabularies,
)


def collect_results(gold, predictions, training, schema, entity_level,
                    predicate_level, *, group, projections=()):
    """Keep training support, fixed-population errors and conditional errors apart.

    Entity support counts two argument-category occurrences per candidate, not
    unique mentions. Predicate support counts positive candidate-label occurrences.
    Multilabel confusions use complete sets, never a forced single-label matrix.
    """
    gold, predictions, training = list(gold), list(predictions), list(training)
    score = evaluate_condition(gold, predictions, schema, entity_level,
                               predicate_level, group=group)
    if not score['coverage']['execution_complete']:
        raise ValueError('Complete, unique and identity-matched predictions required')
    if not training or len({example_id(r) for r in training}) != len(training):
        raise ValueError('Nonempty unique frozen training population required')
    el, pl = vocabularies(schema, entity_level, predicate_level)
    lookup = {example_id(r): r for r in predictions}
    train_e, train_p = Counter(), Counter()
    for row in training:
        t = row['target']
        if not set(t['relations']) <= set(pl) or any(t[k] not in el for k in ('entity_a_type', 'entity_b_type')):
            raise ValueError('Training categories differ from evaluation schema')
        train_e.update(t[k] for k in ('entity_a_type', 'entity_b_type'))
        train_p.update(set(t['relations']))
    existence, ec, pc = Counter(), Counter(), Counter()
    strict = {p: Counter() for p in pl}
    conditional, conditional_ids = [], []
    for row in gold:
        output = normalise_prediction(row, lookup[example_id(row)], group, el, pl)
        v = output['prediction'] if output['status'] in VALID else None
        target = row['target']; truth = set(target['relations'])
        pred = set(v['relations']) if v else set()
        gs = 'positive' if truth else 'negative'
        ps = ('positive' if pred else 'negative') if v else 'unavailable'
        existence[gs, ps] += 1
        typed = v is not None and all(v[k] == target[k] for k in ('entity_a_type', 'entity_b_type'))
        for label in pl:
            matched = typed and label in truth & pred
            strict[label].update(tp=int(matched), fp=int(label in pred and not matched), fn=int(label in truth and not matched))
        for k in ('entity_a_type', 'entity_b_type'):
            ec[target[k], v[k] if v else 'UNAVAILABLE'] += 1
        pc[tuple(sorted(truth)), tuple(sorted(pred)) if v else None] += 1
        if truth and pred:
            conditional.append((truth, pred)); conditional_ids.append(example_id(row))
    metrics = score['metrics']
    predicates = {p: {**m, 'training_support': train_p[p], 'predicted': m['tp'] + m['fp'],
                      'unsupported_in_evaluation': m['support'] == 0,
                      'strict_joint': prf(**strict[p])}
                  for p, m in metrics['predicate_classification']['per_class'].items()}
    entities = None if metrics['entity_argument'] is None else {
        e: {**m, 'training_support': train_e[e], 'predicted': m['tp'] + m['fp']}
        for e, m in metrics['entity_argument']['per_class'].items()}
    common = {}
    for e, p in projections:
        projected = evaluate_condition(gold, predictions, schema, entity_level,
                                       predicate_level, group=group, common_level=(e, p))
        assert projected['coverage'] == score['coverage']
        common[e + '/' + p] = projected
    return {'format': 'complete-extraction-result-collection/1', 'primary': score,
            'counting_units': {'entity': 'candidate argument-category occurrence; two per candidate',
                               'predicate': 'positive candidate-label occurrence; multilabel sets retained'},
            'training_candidates': len(training), 'training_entity_support': dict(train_e),
            'training_predicate_support': dict(train_p), 'entities': entities, 'predicates': predicates,
            'relation_existence': {g: {p: existence[g, p] for p in ('positive', 'negative', 'unavailable')}
                                   for g in ('positive', 'negative')},
            'entity_confusions': [{'gold': g, 'predicted': p, 'count': n} for (g, p), n in ec.most_common()],
            'predicate_set_confusions': [{'gold': list(g), 'predicted': list(p) if p is not None else None, 'count': n}
                                         for (g, p), n in pc.most_common()],
            'conditional_predicate': {'definition': 'Gold-positive AND valid predicted-positive candidates only; secondary analysis.',
                'included': len(conditional), 'example_ids': conditional_ids,
                'gold_positive_candidates': sum(existence['positive', p] for p in ('positive', 'negative', 'unavailable')),
                'metrics': set_metrics(conditional, pl)}, 'common_projections': common,
            'projection_interpretation': 'Post-hoc projections of this completed prediction population, not newly executed schema conditions.'}
