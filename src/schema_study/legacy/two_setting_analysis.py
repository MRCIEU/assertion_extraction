"""Stage 7 fixed-population analysis adapters; scoring stays in joint_evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product

from schema_study.design.joint_contract import EXECUTION_FIELDS, identity, validate_target
from schema_study.extraction_evaluation.joint_evaluation import common_space, evaluate
from schema_study.semantics.integrated_semantics import prediction_adapter, expected_slot
from schema_study.semantics.semantic_evaluation import assertion_support, coverage_summary

VERSION = 'scientific-analysis/1.0'
SETTINGS = ('zero_shot', 'mixed_schema_lora')
STATUSES = {'valid_positive', 'valid_negative', 'parse_failure', 'invalid_label_or_shape',
            'runtime_failure', 'incomplete_output', 'missing_prediction'}
BINDINGS = ('request_id', 'candidate_id', 'dataset', 'split', 'document_id', 'condition',
            'schema_id', 'population_id', 'prompt_sha256', 'source_sha256', 'entity_a_id', 'entity_b_id')


def planned_matrix():
    """Unexecuted cells have no empirical numbers, including failure rates."""
    return [dict(dataset=d, split='test' if d == 'biored' else 'bc8', entity_level=e, predicate_level=p,
                 learning_setting=s, run_state='unexecuted', metrics=None)
            for d, e, p, s in product(('biored', 'bc8'),
                                     ('E0', 'E1', 'E2', 'E3', 'E4', 'E5'),
                                     ('P0', 'P1', 'P2', 'P3'), SETTINGS)]


def unique(rows, field):
    result = {r[field]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate ' + field + '; resolve retries explicitly upstream')
    return result


def categories(schema, entity_level, predicate_level):
    ent = next(x['categories'] for x in schema['levels'] if x['level_id'] == entity_level)
    pred = next(x['categories'] for x in schema['predicate_levels'] if x['level_id'] == predicate_level)
    return ent, pred


def validate_execution(execution, setting):
    if set(EXECUTION_FIELDS) - set(execution):
        raise ValueError('Incomplete execution identity')
    if any(execution[k] is None for k in EXECUTION_FIELDS if k != 'adapter_sha256'):
        raise ValueError('Unknown execution identity')
    if setting not in SETTINGS or execution['learning_setting'] != setting:
        raise ValueError('Learning setting mismatch')
    if (execution['adapter_sha256'] is None) != (setting == 'zero_shot'):
        raise ValueError('Adapter/setting mismatch')


def analysis_rows(references, predictions, candidates, schema, *, setting,
                  expected_executions, semantic_links=None):
    """One cell per call. Expected execution identities bind missing outputs too.

    semantic_links is keyed by request_id and contains accepted correspondence
    identity, source finding IDs, availability, and optional measurement IDs.
    No source text or raw model output is copied into this analysis contract.
    """
    refs = unique(references, 'request_id')
    preds = unique(predictions, 'request_id')
    cands = unique(candidates, 'candidate_id')
    links = semantic_links or {}
    if set(preds) - set(refs) or set(links) - set(refs) or set(expected_executions) != set(refs):
        raise ValueError('Population/expected execution mismatch')
    if len({(r['dataset'], r['split'], r['condition'], r['population_id'], r['schema_id'])
            for r in references}) != 1:
        raise ValueError('Supply exactly one nonempty evaluation cell')
    output = []
    for rid, ref in refs.items():
        e, p = ref['condition'].split('/')
        if ref['schema_id'] != schema['schema_id']:
            raise ValueError('Schema identity mismatch')
        ent, predicates = categories(schema, e, p)
        el, pl = [x['label'] for x in ent], [x['label'] for x in predicates]
        validate_target(ref['target'], el, pl)
        exe = expected_executions[rid]
        validate_execution(exe, setting)
        row = preds.get(rid)
        if row:
            if any(row[k] != ref[k] for k in BINDINGS) or row['execution'] != exe:
                raise ValueError('Prediction/reference/execution binding mismatch')
            if row.get('target') != ref['target']:
                raise ValueError('Prediction embeds a different reference target')
            status = row['status']
            if status not in STATUSES or status == 'missing_prediction':
                raise ValueError('Unknown or fabricated ledger status')
            value = row.get('prediction') if status.startswith('valid_') else None
            if value is not None:
                validate_target(value, el, pl)
                if bool(value['relations']) != (status == 'valid_positive'):
                    raise ValueError('Status/relations mismatch')
            elif status.startswith('valid_'):
                raise ValueError('Valid output missing its value')
            semantic = prediction_adapter(row)
        else:
            status, value = 'missing_prediction', None
            semantic = {**expected_slot(ref['candidate_id'], ref['condition'], ref['population_id'],
                                        ref['schema_id'], exe), 'prediction_id': None}
        candidate = cands[ref['candidate_id']]
        for field in ('dataset', 'split', 'document_id', 'entity_a_id', 'entity_b_id'):
            if candidate[field] != ref[field]:
                raise ValueError('Candidate/reference identity mismatch')
        link = links.get(rid)
        if link and (link.get('reference_identity') != identity(ref)
                     or link.get('prediction_identity') != semantic['prediction_id']
                     or not link.get('correspondence_identity')):
            raise ValueError('Unbound semantic finding correspondence')
        output.append({
            **{k: ref[k] for k in BINDINGS}, 'analysis_version': VERSION,
            'entity_level': e, 'predicate_level': p, 'learning_setting': setting,
            'analysis_id': identity([rid, exe]), 'reference_identity': identity(ref),
            'prediction_identity': semantic['prediction_id'], 'execution_identity': identity(exe),
            'semantic_condition_id': semantic['condition_id'],
            'native_entity_labels': {s: candidate['native_'+s] for s in ('a', 'b')},
            'gold_entity_labels': {s: ref['target']['entity_'+s+'_type'] for s in ('a', 'b')},
            'predicted_entity_labels': {s: value['entity_'+s+'_type'] if value else None for s in ('a', 'b')},
            'gold_relation_labels': ref['target']['relations'],
            'predicted_relation_labels': value['relations'] if value else None,
            'status': status, 'execution_status': row.get('execution_status') if row else 'missing',
            'output_complete': row.get('output_complete') if row else False,
            'semantic_measurement_availability': link.get('availability') if link else None,
            'source_finding_ids': link.get('source_finding_ids', []) if link else [],
            'semantic_correspondence_identity': link['correspondence_identity'] if link else None,
            'semantic_measurement_identities': link.get('measurement_identities', {}) if link else {},
        })
    return output


def evaluate_cell(references, predictions, schema, *, run_state, candidates=None):
    """The caller first validates ledger bindings with analysis_rows."""
    if run_state not in ('unexecuted', 'partial', 'complete'):
        raise ValueError('Explicit run state required')
    if run_state == 'unexecuted':
        if predictions:
            raise ValueError('Unexecuted cell contains predictions')
        return {'run_state': run_state, 'metrics': None}
    if not references or len({r['condition'] for r in references}) != 1:
        raise ValueError('One nonempty condition required')
    e, p = references[0]['condition'].split('/')
    ent, pred = categories(schema, e, p)
    result = evaluate(references, predictions, [x['label'] for x in ent],
                      [x['label'] for x in pred], entity_level=e)
    n, statuses = result['population'], result['statuses']
    result['failure_rates'] = {s: statuses.get(s, 0) / n for s in sorted(STATUSES)}
    result['invalid_output_rate'] = sum(statuses.get(s, 0) for s in
        ('parse_failure', 'invalid_label_or_shape')) / n
    result['incomplete_output_rate'] = statuses.get('incomplete_output', 0) / n
    if candidates is not None and e != 'E0':
        from schema_study.execution.integrated_acceptance import typing_breakdown
        result['typing_strata'] = typing_breakdown(references, predictions, ent,
                                                  unique(candidates, 'candidate_id'))
    else:
        result['typing_strata'] = None
    return {'run_state': run_state, 'metrics': result}


def mapped_cell(references, predictions, schema, *, target_entity, target_predicate):
    """Map gold and valid predictions. Failures remain failures; sets deduplicate."""
    refs, preds = deepcopy(references), deepcopy(predictions)
    source = unique(refs, 'request_id')
    if set(unique(preds, 'request_id')) - set(source):
        raise ValueError('Prediction outside frozen population')
    for r in refs:
        e, p = r['condition'].split('/')
        r['target'] = common_space(schema, r['target'], e, target_entity, p, target_predicate)
        r['condition'] = target_entity + '/' + target_predicate
    original = {r['request_id']: r for r in references}
    for r in preds:
        e, p = original[r['request_id']]['condition'].split('/')
        if r['status'] in ('valid_positive', 'valid_negative'):
            r['prediction'] = common_space(schema, r['prediction'], e, target_entity, p, target_predicate)
        r['condition'] = target_entity + '/' + target_predicate
        r['target'] = source[r['request_id']]['target']
    return refs, preds


def shared_targets(*reference_sets):
    """Require identical candidates AND gold targets after common-space mapping."""
    def index(rows):
        keyed = {}
        for r in rows:
            key = (r['dataset'], r['split'], r['document_id'], r['candidate_id'])
            if key in keyed:
                raise ValueError('Duplicate paired candidate')
            keyed[key] = (r['entity_a_id'], r['entity_b_id'], r['target'], r['condition'], r['population_id'], r['schema_id'], r['source_sha256'])
        return keyed
    values = [index(rows) for rows in reference_sets]
    if not values or not values[0] or any(x != values[0] for x in values[1:]):
        raise ValueError('Conditions do not share identical evaluation targets')
    return len(values[0])


def semantic_summary(rows, *, expected_finding_ids, role, additional_predicted_positives=()):
    """One condition and role; reuse frozen support and completeness definitions."""
    if role not in ('reference', 'prediction') or any(r['role'] != role for r in rows):
        raise ValueError('Separate reference and prediction measurements')
    if not rows or len({(r['analysis_condition'], r['dataset'], r['split'], r['population_id'], r['schema_id']) for r in rows}) != 1:
        raise ValueError('One bound semantic analysis cell required')
    by_id = unique(rows, 'finding_id')
    if len(expected_finding_ids) != len(set(expected_finding_ids)) or set(by_id) != set(expected_finding_ids):
        raise ValueError('Semantic findings must retain the fixed expected population')
    coverage = coverage_summary(rows)
    if additional_predicted_positives and role != 'prediction':
        raise ValueError('Additional positives belong to predictions only')
    all_rows = list(rows) + list(additional_predicted_positives)
    unique(all_rows, 'finding_id')
    if any(any(r[k] != rows[0][k] for k in ('analysis_condition', 'dataset', 'split', 'population_id', 'schema_id')) for r in all_rows):
        raise ValueError('Mixed semantic analysis conditions')
    if any(r['role'] != role or not r['assertion_exists'] for r in additional_predicted_positives):
        raise ValueError('Additional support population must contain predicted positives')
    supports = []
    counts, availability = Counter(), Counter()
    for r in all_rows:
        if not r.get('measurement_identity') or not r.get('correspondence_identity'):
            raise ValueError('Accepted measurement and correspondence identities required')
        s = assertion_support(r['atom_judgments'], assertion_exists=r['assertion_exists'])
        supports.append({'finding_id': r['finding_id'], **s})
        counts.update(s.get('counts', {}))
        availability[r['availability']] += 1
    # Pool atoms through the frozen implementation, using qualified identities.
    atoms = [{'atom_id': identity([r['finding_id'], a['atom_id']]), 'label': a.get('label')}
             for r in all_rows for a in r['atom_judgments']]
    pooled = assertion_support(atoms, assertion_exists=any(r['assertion_exists'] for r in all_rows))
    # Unknown atom counts must not be hidden by pooling only assessable findings.
    if any(s['status'] == 'unassessable' and not s['denominator'] for s in supports):
        pooled = {**pooled, 'score': None, 'status': 'unassessable_unknown_atom_denominator'}
    return {'role': role, 'coverage': coverage, 'support': pooled, 'per_finding_support': supports,
            'availability': dict(availability), 'proposition_counts': dict(counts),
            'unlocalisable_predicted_positives': sum(bool(r.get('unlocalisable_positive')) for r in all_rows),
            'additional_predicted_positives': len(additional_predicted_positives),
            'operational_residual_exclusions': sum(r['operational_residual_exclusions'] for r in all_rows)}


def document_metric_blocks(cells, schema, *, target_entity, target_predicate):
    """Return paired document sufficient statistics using only the accepted scorer.

    cells maps analysis condition names to {references, predictions}. Inputs must
    already pass analysis_rows. Mapping is explicit even for identical targets.
    """
    if not cells or any(cell.get('run_state') != 'complete' for cell in cells.values()):
        raise ValueError('Formal paired inference requires explicitly finalised cells')
    mapped = {name: mapped_cell(cell['references'], cell['predictions'], schema,
                                target_entity=target_entity, target_predicate=target_predicate)
              for name, cell in cells.items()}
    shared_targets(*(ref for ref, _ in mapped.values()))
    output = defaultdict(dict)
    for name, (references, predictions) in mapped.items():
        by_doc, by_pred = defaultdict(list), unique(predictions, 'request_id')
        for row in references:
            by_doc[(row['dataset'], row['split'], row['document_id'])].append(row)
        for doc, refs in by_doc.items():
            preds = [by_pred[r['request_id']] for r in refs if r['request_id'] in by_pred]
            output[identity(doc)][name] = evaluate_cell(refs, preds, schema, run_state='complete')['metrics']
    return dict(output)


def certainty_outcome_rows(references, predictions, schema, *, setting, correspondences):
    """Join accepted source localisation to outcomes from the existing scorer.

    correspondences[candidate_id] is a list, preserving multiple findings rather
    than silently choosing one. Empty/unavailable localisation must be supplied
    as an explicit unavailable row so selection coverage retains its denominator.
    Ledger bindings must first pass analysis_rows.
    """
    if setting not in SETTINGS or any(r['condition'] != 'E2/P3' for r in references):
        raise ValueError('Certainty primary outcomes require E2/P3 and a known setting')
    if set(correspondences) != {r['candidate_id'] for r in references}:
        raise ValueError('Correspondence must retain the full candidate population')
    preds = unique(predictions, 'request_id')
    if set(preds) - set(unique(references, 'request_id')):
        raise ValueError('Prediction outside fixed certainty population')
    output = []
    for ref in references:
        links = correspondences[ref['candidate_id']]
        if not links:
            raise ValueError('Unavailable localisation requires an explicit row')
        pred = [preds[ref['request_id']]] if ref['request_id'] in preds else []
        scores = evaluate_cell([ref], pred, schema, run_state='complete')['metrics']
        for link in links:
            if link.get('reference_identity') != identity(ref) or not link.get('correspondence_identity'):
                raise ValueError('Unbound certainty correspondence')
            output.append({**link, **{k: ref[k] for k in ('dataset','document_id','candidate_id','condition')},
                'learning_setting': setting, 'gold_positive': bool(ref['target']['relations']),
                'existence_correct': int(scores['relation_existence']['micro']['tp'] == 1),
                'predicate_correct': int(scores['relation_exact_accuracy'] == 1),
                'strict_correct': int(scores['relation_exact_accuracy'] == 1 and scores['pair_typing_accuracy'] == 1)})
    return output
