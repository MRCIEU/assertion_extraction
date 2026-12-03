"""Model-free semantic interfaces for the frozen A/B/C formal matrix.

The matrix is supplied from its accepted private manifest; this module never
reconstructs a source inventory or reads formal predictions implicitly.
"""
from __future__ import annotations

import math
from collections import Counter

from schema_study.execution.production_assets import QWEN8_REVISION, BIOMEDBERT_REVISION
from schema_study.semantics.semantic_evaluation import cache_key, stable_hash

VERSION = 'semantic-formal-three-groups/1'
FORMAL_VERSION = 'formal-three-groups/2.0.0'
GROUPS = {
    'A': ('Qwen/Qwen3-8B', QWEN8_REVISION, 'zero_shot'),
    'B': ('Qwen/Qwen3-8B', QWEN8_REVISION, 'independent_qlora'),
    'C': ('microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',
          BIOMEDBERT_REVISION, 'independent_full_finetuning'),
}
TERMINAL = frozenset({
    'valid_positive', 'valid_negative', 'parse_failure', 'invalid_label_or_shape',
    'runtime_failure', 'execution_failure', 'incomplete_output',
    'missing_prediction', 'duplicate_prediction', 'identity_mismatch',
})
VALID = frozenset({'valid_positive', 'valid_negative'})


def bind_formal_matrix(matrix, *, expected_sha256):
    """Bind exact decoded accepted rows, then validate all 72 scientific slots."""
    if stable_hash(matrix) != expected_sha256:
        raise ValueError('Accepted decoded matrix hash differs')
    if len(matrix) != 72:
        raise ValueError('Exactly 72 formal scientific conditions required')
    slots = {}
    cells = {g: set() for g in GROUPS}
    for row in matrix:
        group = row['group']
        if group not in GROUPS:
            raise ValueError('Unknown formal group')
        model, revision, strategy = GROUPS[group]
        if (row['model_id'], row['model_revision'], row['learning_strategy']) != (model, revision, strategy):
            raise ValueError('Frozen group model or learning strategy differs')
        e, p = row['entity_level'], row['predicate_level']
        cid = 'formal-v2.' + group + '.' + e + '.' + p
        if row['condition_id'] != cid or cid in slots or row['task_version'] != FORMAL_VERSION:
            raise ValueError('Duplicate or foreign formal condition identity')
        if not row.get('schema_id') or not row.get('protocol_sha256') or not row.get('dataset_versions'):
            raise ValueError('Frozen schema, protocol and data versions required')
        slots[cid] = {k: row[k] for k in ('condition_id', 'group', 'entity_level',
                    'predicate_level', 'model_id', 'model_revision', 'learning_strategy',
                    'schema_id', 'protocol_sha256', 'dataset_versions')}
        cells[group].add((e, p))
    if any(len(cells[g]) != 24 for g in GROUPS) or not cells['A'] == cells['B'] == cells['C']:
        raise ValueError('All three groups must share the exact 24 E/P cells')
    expected_cells = {(e, p) for e, _ in cells['A'] for _, p in cells['A']}
    if cells['A'] != expected_cells:
        raise ValueError('Formal E/P Cartesian matrix is incomplete')
    for key in ('schema_id', 'protocol_sha256', 'dataset_versions'):
        if len({stable_hash(r[key]) for r in slots.values()}) != 1:
            raise ValueError('Group populations or schema versions differ')
    payload = {'version': VERSION, 'accepted_matrix_sha256': expected_sha256,
               'slots': slots, 'valid_cells': sorted(cells['A']),
               'scientific_conditions': 72, 'formal_execution_authorised': False}
    return {**payload, 'binding_sha256': stable_hash(payload)}


def _check_binding(binding):
    value = {k: v for k, v in binding.items() if k != 'binding_sha256'}
    if binding.get('binding_sha256') != stable_hash(value) or binding.get('version') != VERSION:
        raise ValueError('Semantic formal matrix binding changed')
    if binding.get('scientific_conditions') != 72 or len(binding.get('slots', {})) != 72:
        raise ValueError('Incomplete formal matrix binding')


def prediction_occurrence(row, candidate, binding, condition_id, *, execution=None):
    """Join a normalized formal prediction to its frozen source correspondence.

Normalization/label validation remains owned by formal_evaluation_v2. A missing
row is explicit unavailable work, with no fabricated execution identity. The
execution argument binds actual model/configuration/checkpoint/adapter and the
canonical grant; it is never used in source-only measurement cache identities.
"""
    _check_binding(binding)
    condition = binding['slots'][condition_id]
    if (candidate['dataset'], candidate['split']) not in {('biored', 'test'), ('bc8', 'bc8')}:
        raise ValueError('Only final-corpus semantic occurrences accepted')
    for key in ('candidate_id', 'document_id', 'source_version'):
        if not candidate.get(key):
            raise ValueError('Exact frozen candidate/source correspondence required')
    expected_id = stable_hash([FORMAL_VERSION, condition_id, candidate['candidate_id']])
    status = 'missing_prediction' if row is None else row.get('status')
    if status not in TERMINAL:
        raise ValueError('Prediction must first receive a terminal formal status')
    if row is not None:
        if row.get('condition_id') != condition_id or row.get('example_id', row.get('request_id')) != expected_id:
            raise ValueError('Prediction does not match frozen scientific occurrence')
        for field in ('candidate_id', 'document_id', 'dataset', 'split'):
            if field in row and row[field] != candidate[field]:
                raise ValueError('Prediction source identity mismatch')
    if row is not None and status != 'missing_prediction':
        required = ('execution_id', 'condition_id', 'model_id', 'model_revision', 'adapter_identity',
                    'checkpoint_identity', 'configuration_sha256', 'formal_condition_binding',
                    'execution_receipt', 'data_identity')
        if not isinstance(execution, dict) or any(not execution.get(k) for k in required):
            raise ValueError('Complete actual execution identity required')
        if execution['condition_id'] != condition_id:
            raise ValueError('Execution checkpoint/adapter belongs to another condition')
        if (execution['model_id'], execution['model_revision']) != (condition['model_id'], condition['model_revision']):
            raise ValueError('Execution model differs from its formal group')
        if condition['group'] != 'B' and execution['adapter_identity'] != 'none':
            raise ValueError('Only the QLoRA group accepts an adapter')
        if condition['group'] == 'B' and execution['adapter_identity'] == 'none':
            raise ValueError('Condition-specific QLoRA adapter identity required')
        if row.get('binding') != execution['formal_condition_binding']:
            raise ValueError('Formal output binding differs from declared execution')
        for key in ('configuration_sha256', 'data_identity', 'model_revision', 'execution_receipt'):
            if key in row and row[key] != execution[key]:
                raise ValueError('Formal output execution provenance differs')
    if row is None and execution is not None:
        raise ValueError('Unsubmitted/missing work cannot acquire an invented execution')
    prediction = row.get('prediction') if row is not None and status in VALID else None
    if status in VALID:
        if not isinstance(prediction, dict) or not isinstance(prediction.get('relations'), list):
            raise ValueError('Validated structured assertion required')
        if bool(prediction['relations']) != (status == 'valid_positive'):
            raise ValueError('Positive/negative status contradicts assertion')
    source_id = stable_hash([candidate['source_version'], candidate['dataset'],
                            candidate['document_id'], candidate['candidate_id']])
    return {**condition, 'slot': condition_id, 'candidate_id': candidate['candidate_id'],
            'document_id': candidate['document_id'], 'corpus': candidate['dataset'],
            'split': candidate['split'], 'source_version': candidate['source_version'],
            'source_occurrence_id': source_id, 'example_id': expected_id,
            'prediction_occurrence_id': stable_hash([expected_id, execution, status]),
            'execution': execution, 'status': status, 'prediction': prediction,
            'assertion_present': status == 'valid_positive' if status in VALID else None,
            'matrix_binding_sha256': binding['binding_sha256']}


def observed_positive_union(candidates, binding, predictions, *, final=False):
    """Allow provisional work, never mistake 71 slots or failures for negatives."""
    _check_binding(binding)
    index = {c['candidate_id']: c for c in candidates}
    if len(index) != len(candidates):
        raise ValueError('Duplicate frozen candidate')
    for c in candidates:
        if (c['dataset'], c['split']) not in {('biored', 'test'), ('bc8', 'bc8')}:
            raise ValueError('Final corpus frame required')
    seen, positive, unresolved = set(), set(), set()
    statuses = Counter()
    for row in predictions:
        cid, slot = row['candidate_id'], row['slot']
        pair = (cid, slot)
        if cid not in index or slot not in binding['slots'] or pair in seen or row['status'] not in TERMINAL:
            raise ValueError('Foreign, repeated or unresolved prediction record')
        if row.get('matrix_binding_sha256') != binding['binding_sha256']:
            raise ValueError('Prediction belongs to another formal matrix')
        condition = binding['slots'][slot]
        if any(row.get(k) != condition[k] for k in ('condition_id', 'group', 'entity_level', 'predicate_level', 'model_id', 'model_revision')):
            raise ValueError('Prediction scientific slot identity differs')
        candidate = index[cid]
        if any(row.get(k) != candidate[v] for k, v in (('corpus', 'dataset'), ('split', 'split'), ('document_id', 'document_id'), ('source_version', 'source_version'))):
            raise ValueError('Prediction source correspondence differs')
        seen.add(pair)
        statuses[row['status']] += 1
        if row['status'] == 'valid_positive':
            positive.add(cid)
        elif row['status'] != 'valid_negative':
            unresolved.add(cid)
    missing_counts = {cid: 72 - sum((cid, s) in seen for s in binding['slots']) for cid in index}
    unresolved.update(cid for cid, n in missing_counts.items() if n)
    complete = not any(missing_counts.values())
    if final and not complete:
        raise ValueError('Final union requires terminal records for every candidate and all 72 slots')
    frame = [index[cid] for cid in sorted(positive) if not index[cid]['gold_fine_relations']]
    unknown_unannotated = sorted(cid for cid in unresolved - positive if not index[cid]['gold_fine_relations'])
    return {'version': VERSION, 'matrix_binding_sha256': binding['binding_sha256'],
            'candidates': frame, 'provisional': not (final and complete),
            'terminal_matrix_complete': complete,
            'final_population_estimation_allowed': bool(final and complete),
            'missing_slots_by_candidate': {cid: n for cid, n in missing_counts.items() if n},
            'unresolved_no_observed_positive_ids': unknown_unannotated,
            'candidates_with_any_unresolved_slots': sorted(unresolved),
            'status_counts': dict(statuses), 'observed_slots': len(seen),
            'expected_slots': len(index) * 72,
            'scope': 'observed valid-positive union; unresolved latent positives remain unknown',
            'performance_values_used': False,
            'sampling': 'reuse semantic_sampling.stratified_sample, unannotated_observed_positive, at most 250 per corpus'}


def bind_frozen_reference_sample(sample, binding):
    """Attach the new matrix without redrawing or changing original pi/weights."""
    _check_binding(binding)
    if sample.get('frame') != 'reference_positive' or sample.get('sample_hash') != stable_hash(sample['selected']):
        raise ValueError('Frozen reference sample identity differs')
    return {'version': VERSION, 'sample': sample, 'frozen_sample_sha256': stable_hash(sample),
            'matrix_binding_sha256': binding['binding_sha256'], 'redrawn': False,
            'matching': 'same frozen reference-positive sample for all 72 scientific conditions',
            'weights_and_document_clusters_preserved': True}


def deduplicate_measurements(requests, evaluator_identity):
    """Use existing cache_key and full evaluator protocol, retaining occurrences.

evaluator_identity is the complete frozen measurement protocol, not an informal
model name. Call separately per stage/protocol. No group enters inference keys.
"""
    if not isinstance(evaluator_identity, dict) or not evaluator_identity:
        raise ValueError('Full frozen evaluator protocol required')
    inputs, occurrences, seen_occurrences = {}, [], set()
    for row in requests:
        if row['protocol'] != evaluator_identity:
            raise ValueError('Different evaluator identities cannot share a batch')
        key = cache_key(row['stage'], row['inputs'], evaluator_identity)
        if row.get('cache_key', key) != key:
            raise ValueError('Measurement content identity changed')
        occurrence = row['occurrence']
        oid = stable_hash(occurrence)
        if not occurrence or oid in seen_occurrences:
            raise ValueError('Duplicate or empty scientific occurrence')
        seen_occurrences.add(oid)
        inputs.setdefault(key, {'cache_key': key, 'stage': row['stage'], 'inputs': row['inputs'],
                                'protocol': evaluator_identity})
        occurrences.append({'cache_key': key, 'occurrence': occurrence})
    return {'requests': list(inputs.values()), 'occurrences': occurrences,
            'evaluator_identity_sha256': stable_hash(evaluator_identity),
            'cache_backend': 'existing_MeasurementCache_SQLite', 'execution_authorised': False}


def incremental_workload(plan, cache, *, exact_input_tokens=None, requests_per_second=None,
                         prediction_matrix_complete=False, all_stage_requests_complete=False):
    """Report measured workload only; never extrapolate missing formal content."""
    pending = [r for r in plan['requests'] if cache.get(r['cache_key']) is None]
    counts = Counter(r['stage'] for r in plan['requests'])
    tokens = None
    if exact_input_tokens is not None:
        if set(exact_input_tokens) != {r['cache_key'] for r in plan['requests']}:
            raise ValueError('Token inventory does not cover the exact known request set')
        if any(type(n) is not int or n < 1 for n in exact_input_tokens.values()):
            raise ValueError('Actual positive integer token counts required')
        tokens = sum(exact_input_tokens[r['cache_key']] for r in pending)
    if requests_per_second is not None and (not math.isfinite(requests_per_second) or requests_per_second <= 0):
        raise ValueError('Measured positive finite throughput required')
    return {'known_unique_by_stage': dict(counts), 'known_unique_requests': len(plan['requests']),
            'known_scientific_occurrences': len(plan['occurrences']),
            'cached': len(plan['requests']) - len(pending), 'pending': len(pending),
            'pending_input_tokens': tokens,
            'estimated_forward_seconds_known_requests': len(pending) / requests_per_second if requests_per_second else None,
            'prediction_matrix_complete': prediction_matrix_complete,
            'all_stage_requests_complete': all_stage_requests_complete,
            'complete_formal_workload_known': bool(prediction_matrix_complete and all_stage_requests_complete),
            'unknown_future_prediction_dependent_requests': not prediction_matrix_complete,
            'full_cost_including_loading_and_scheduler': None,
            'GPU_or_CPU_execution_authorised': False}
