"""Formal condition state and BP1 execution gates; ResourceLedger alone owns resources.

Importing this module never imports Torch, queries a scheduler, reserves resources
or submits a job. Preparation APIs only build/validate data. Runtime is entered
only by an explicitly approved, already reserved and running allocation.
"""
from __future__ import annotations
from schema_study.execution.site_paths import CANONICAL_LEDGER_PATH

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager

from schema_study.execution.resource_contract import digest, require, timestamp, utc_now, validate_approval
from schema_study.execution.ledger_lock import ledger_lock

VERSION = 'formal-governance-v2'
CANONICAL_LEDGER = CANONICAL_LEDGER_PATH
STATES = ('PLANNED', 'PREPARED', 'PENDING_HARDWARE_VALIDATION', 'PENDING_RESOURCE_AUTHORISATION',
          'READY', 'SUBMITTED', 'RUNNING', 'COMPLETED', 'VALIDATED', 'FAILED',
          'BLOCKED_SCIENTIFIC_DECISION', 'BLOCKED_IMPLEMENTATION')
TRANSITIONS = {
    'PLANNED': {'PREPARED', 'BLOCKED_SCIENTIFIC_DECISION', 'BLOCKED_IMPLEMENTATION'},
    'PREPARED': {'PENDING_HARDWARE_VALIDATION', 'PENDING_RESOURCE_AUTHORISATION', 'READY'},
    'PENDING_HARDWARE_VALIDATION': {'PENDING_RESOURCE_AUTHORISATION', 'READY', 'BLOCKED_IMPLEMENTATION'},
    'PENDING_RESOURCE_AUTHORISATION': {'READY', 'PENDING_HARDWARE_VALIDATION'},
    'READY': {'SUBMITTED', 'PENDING_HARDWARE_VALIDATION', 'PENDING_RESOURCE_AUTHORISATION'},
    'SUBMITTED': {'RUNNING', 'FAILED'}, 'RUNNING': {'COMPLETED', 'FAILED'},
    'COMPLETED': {'VALIDATED', 'FAILED'}, 'VALIDATED': set(),
    'FAILED': {'PENDING_RESOURCE_AUTHORISATION', 'BLOCKED_IMPLEMENTATION'},
    'BLOCKED_SCIENTIFIC_DECISION': {'PLANNED'}, 'BLOCKED_IMPLEMENTATION': {'PLANNED'},
}
HEX64 = re.compile(r'[0-9a-f]{64}')


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    """Replace a small journal under its caller-owned lock; fsync file and directory."""
    path = Path(path)
    require(not path.is_symlink(), 'Symlinked output prohibited')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, path)
        parent = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(parent)
        finally: os.close(parent)
    finally:
        if os.path.exists(name): os.unlink(name)


def read_bound(ref):
    require(isinstance(ref, dict) and set(ref) >= {'path', 'sha256'}, 'Bound file reference absent')
    path = Path(ref['path'])
    require(path.is_absolute() and path.is_file() and file_hash(path) == ref['sha256'], 'Bound file changed')
    if ref.get('encoding') == 'jsonl':
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(ref.get('encoding', 'json') == 'json', 'Unsupported bound manifest encoding')
    return json.loads(path.read_text())


class ConditionJournal:
    """Scientific status projection, NEVER an independent budget/allocation ledger."""
    def __init__(self, path, matrix_hash, condition_ids, *, canonical_ledger=CANONICAL_LEDGER):
        self.path = Path(path)
        require(HEX64.fullmatch(matrix_hash) is not None, 'Matrix hash absent')
        require(len(set(condition_ids)) == len(condition_ids), 'Duplicate conditions')
        self.identity = {'format': VERSION, 'matrix_sha256': matrix_hash,
                         'canonical_resource_ledger': canonical_ledger,
                         'condition_ids': sorted(condition_ids)}

    def initialise(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_lock(self.path.with_suffix(self.path.suffix + '.lock')):
            if self.path.exists(): return self._read()
            data = {**self.identity, 'conditions': {cid: {'state': 'PLANNED', 'allocation_references': []}
                                                  for cid in self.identity['condition_ids']}, 'events': []}
            atomic_json(self.path, data)
            return data

    def _read(self):
        require(not self.path.is_symlink(), 'Symlinked journal')
        data = json.loads(self.path.read_text())
        require(all(data[k] == v for k, v in self.identity.items()), 'Scientific journal identity changed')
        require(set(data['conditions']) == set(self.identity['condition_ids']), 'Condition coverage changed')
        return data

    def transition(self, condition_id, state, *, evidence, allocation_reference=None):
        """Idempotent evidence-bound transitions; caller supplies canonical references."""
        require(state in STATES and isinstance(evidence, dict) and evidence, 'State/evidence absent')
        with ledger_lock(self.path.with_suffix(self.path.suffix + '.lock')):
            data = self._read(); row = data['conditions'][condition_id]
            event = {'condition_id': condition_id, 'from': row['state'], 'to': state,
                     'evidence': evidence, 'allocation_reference': allocation_reference}
            if row['state'] == state:
                require(row.get('last_evidence') == evidence, 'Same state with different evidence')
                return data
            require(state in TRANSITIONS[row['state']], 'Invalid scientific state transition')
            if state in ('SUBMITTED', 'RUNNING'):
                require(isinstance(allocation_reference, dict)
                        and allocation_reference.get('ledger_path') == self.identity['canonical_resource_ledger']
                        and HEX64.fullmatch(allocation_reference.get('execution_id', '')) is not None,
                        'Canonical allocation reference required')
            if state == 'VALIDATED':
                require(evidence.get('complete_population') is True and evidence.get('identity_verified') is True
                        and HEX64.fullmatch(evidence.get('artifact_sha256', '')) is not None,
                        'Result acceptance needs complete population and exact identity')
            if allocation_reference and allocation_reference not in row['allocation_references']:
                row['allocation_references'].append(allocation_reference)
            row.update(state=state, last_evidence=copy.deepcopy(evidence))
            data['events'].append({**event, 'at': utc_now()}); atomic_json(self.path, data)
            return data


def retry_disposition(failure, *, previous_attempts, approved_attempts, diagnosis=None):
    """Never resubmit; classify the exact prerequisites for a separate attempt."""
    require(type(previous_attempts) is int and previous_attempts >= 0, 'Invalid attempt count')
    require(type(approved_attempts) is int and approved_attempts >= 0, 'Invalid approved attempt limit')
    if previous_attempts >= approved_attempts:
        reason = 'authorised_attempts_exhausted'
    elif failure in ('oom', 'infrastructure', 'cuda', 'node_fail') and not diagnosis:
        reason = 'diagnosis_and_explicit_retry_authorisation_required'
    else:
        reason = 'separate_exact_attempt_approval_and_new_reservation_required'
    return {'automatic_retry': False, 'reason': reason, 'failure_class': failure,
            'remaining_authorised_attempt_slots': max(0, approved_attempts - previous_attempts)}


def validate_profile_measurement(measurement, *, expected_identity, operation):
    require(measurement.get('format') == 'formal-measurement-v1', 'Unknown profiling receipt')
    require(measurement.get('status') == 'MEASURED' and measurement.get('synthetic') is False,
            'Actual completed measurement required')
    require(measurement.get('execution_identity') == expected_identity, 'Profiling configuration differs')
    require(measurement.get('operation') == operation and operation in ('inference', 'training'), 'Profiling operation differs')
    for key in ('evidence_sha256', 'environment_sha256', 'effective_config_sha256'):
        require(HEX64.fullmatch(measurement.get(key, '')) is not None, 'Measurement provenance incomplete')
    require(str(measurement.get('job_id', '')).isdigit(), 'Actual allocation evidence missing')
    require(measurement.get('hardware_validated') is True, 'Measured hardware validation missing')
    for key in ('initialisation_seconds', 'peak_memory_mib'):
        require(type(measurement.get(key)) in (int, float) and measurement[key] >= 0
                and math.isfinite(measurement[key]), 'Invalid measurement: ' + key)
    return measurement


def estimate_cost(work, measurement=None, *, expected_identity=None):
    """Estimate matching measured work only; missing evidence stays null, never zero."""
    require(work.get('group') in ('A', 'B', 'C'), 'Unknown formal group')
    operation = work['operation']; require(operation in ('inference', 'training'), 'Unknown operation')
    required = (('training_steps',) if operation == 'training' else
                ('processed_input_tokens',) if work['group'] == 'C' else ('input_tokens', 'output_tokens_bound'))
    require(all(type(work.get(k)) is int and work[k] >= 0 for k in required), 'Invalid workload counts')
    if measurement is None:
        return {'status': 'PENDING_HARDWARE_VALIDATION', 'estimated_seconds': None,
                'allocation_seconds': None, 'physical_gpu_equivalent_seconds': None,
                'required_measurement': operation, 'group': work['group']}
    validate_profile_measurement(measurement, expected_identity=expected_identity, operation=operation)
    require(measurement.get('group') == work['group'], 'Cross-track cost extrapolation prohibited')
    if operation == 'training':
        rate = measurement.get('seconds_per_optimizer_step')
        require(type(rate) in (float, int) and math.isfinite(rate) and rate > 0, 'Measured step time absent')
        seconds = work['training_steps'] * rate
    elif work['group'] == 'C':
        rate = measurement.get('encoder_tokens_per_second')
        require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0, 'Measured encoder throughput absent')
        seconds = work['processed_input_tokens'] / rate
    else:
        rates = [measurement.get('prefill_tokens_per_second'), measurement.get('decode_tokens_per_second')]
        require(all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in rates), 'Measured token rates absent')
        seconds = work['input_tokens'] / rates[0] + work['output_tokens_bound'] / rates[1]
    loads = work.get('independent_model_loads', 1)
    require(type(loads) is int and loads > 0, 'Model load count invalid')
    seconds += loads * measurement['initialisation_seconds']
    reserve = work.get('publication_margin_seconds')
    require(type(reserve) in (int, float) and math.isfinite(reserve) and reserve >= 0, 'Explicit publication margin required')
    unit = measurement.get('accounting_unit')
    require(unit in ('gpu_allocation_seconds', 'mig_instance_seconds'), 'Accounting unit must match platform evidence')
    result = {'status': 'MEASURED_ESTIMATE', 'estimated_seconds': seconds,
              'allocation_seconds': math.ceil((seconds + reserve) / 60) * 60,
              'accounting_unit': unit, 'physical_gpu_equivalent_seconds': None,
              'measurement_sha256': digest(measurement), 'work_sha256': digest(work),
              'not_an_authorisation': True, 'worst_case_output_token_bound': operation == 'inference' and work['group'] != 'C',
              'scope': 'optimizer steps plus initialisation; development evaluation/checkpoint I/O need separate measured units' if operation == 'training'
                       else 'inference only; encoder processed tokens include all overlapping windows' if work['group'] == 'C'
                       else 'prefill and bounded decode plus initialisation'}
    fraction = measurement.get('physical_gpu_fraction')
    if fraction is not None:
        require(measurement.get('physical_gpu_conversion_evidence_sha256') and 0 < fraction <= 1,
                'MIG fraction requires explicit accounting conversion evidence')
        result['physical_gpu_equivalent_seconds'] = seconds * fraction
    return result


def measurement_template(group, operation, identity):
    return {'format': 'formal-measurement-v1', 'group': group, 'operation': operation,
            'status': 'PENDING', 'synthetic': False, 'execution_identity': identity,
            'job_id': None, 'evidence_sha256': None, 'environment_sha256': None,
            'effective_config_sha256': None, 'hardware_validated': False,
            'initialisation_seconds': None, 'peak_memory_mib': None,
            'seconds_per_optimizer_step': None, 'prefill_tokens_per_second': None,
            'decode_tokens_per_second': None, 'encoder_tokens_per_second': None, 'accounting_unit': None,
            'physical_gpu_fraction': None}


def expected_workload(matrix, dataset, token_statistics, configurations):
    """Derive exact scientific presentations/tokens before hardware measurements.

    Training steps use actual full population and fixed configuration; the final
    smaller accumulation group is counted without inventing padded examples.
    C includes every development selection forward pass in training overhead.
    Generated token counts remain unknown; only configured upper bounds appear.
    """
    counts = dataset['counts']
    required_splits = ('biored/train', 'biored/dev', 'biored/test', 'bc8/bc8')
    require(all(type(counts.get(s)) is int and counts[s] > 0 for s in required_splits), 'Complete dataset counts required')
    require({x['group'] for x in matrix} == {'A', 'B', 'C'}
            and len({x['condition_id'] for x in matrix}) == len(matrix), 'Complete unique matrix required')
    cells = {x['granularity'] for x in matrix}
    require(all({x['granularity'] for x in matrix if x['group'] == group} == cells for group in ('A', 'B', 'C')),
            'All groups must cover identical canonical cells')
    qt = {x['condition']: x for x in token_statistics['qwen_training']}
    qe = {(x['condition'], x['split']): x for x in token_statistics['qwen_evaluation']}
    require(len(qt) == len(token_statistics['qwen_training']) and len(qe) == len(token_statistics['qwen_evaluation']),
            'Duplicate token statistics')
    encoder_by_condition = token_statistics.get('encoder_by_condition')
    if encoder_by_condition is not None:
        require(isinstance(encoder_by_condition, dict) and set(encoder_by_condition) == cells,
                'Condition-specific encoder measurements must cover the full matrix')
    else:
        require('status' not in token_statistics['encoder'], 'Encoder token measurements unavailable')
    rows = []
    for condition in matrix:
        group, cell = condition['group'], condition['granularity']
        cfg = configurations[group]; sci, runtime = cfg['scientific'], cfg['runtime']
        require(sci['group'] == group, 'Configuration group mismatch')
        enc = encoder_by_condition[cell] if encoder_by_condition is not None else token_statistics['encoder']
        require('status' not in enc, 'Encoder condition token measurements unavailable')
        train = None
        if group in ('B', 'C'):
            epochs, batch = sci['epochs'], sci['effective_batch_size']
            require(type(epochs) is int and epochs > 0 and type(batch) is int and batch > 0, 'Fixed training schedule absent')
            n = counts['biored/train']; presentations = n * epochs
            steps = math.ceil(n / batch) * epochs
            if group == 'B':
                tokens = qt[cell]
                require(tokens.get('measured') is True and tokens['input']['count'] == n
                        and tokens['output_target']['count'] == n, 'Training token population differs')
                source_tokens = tokens['input']['total'] * epochs
                target_tokens = tokens['output_target']['total'] * epochs
                total_tokens = tokens['sequence']['total'] * epochs
                require(total_tokens == source_tokens + target_tokens, 'Training sequence token sums differ')
                dev_examples = dev_tokens = 0
                max_sequence = tokens['sequence']['max']
            else:
                source = enc['biored/train']['processed_tokens_with_window_overlap']
                dev = enc['biored/dev']['processed_tokens_with_window_overlap']
                require(source['count'] == n and dev['count'] == counts['biored/dev'], 'Encoder token population differs')
                source_tokens = source['total'] * epochs; target_tokens = 0
                total_tokens = source_tokens
                dev_examples = counts['biored/dev'] * epochs; dev_tokens = dev['total'] * epochs
                max_sequence = sci['window_length']
            train = {'training_examples': presentations, 'optimizer_steps': steps,
                     'epochs': epochs, 'effective_batch_size': batch,
                     'last_accumulation_examples_per_epoch': n % batch or batch,
                     'input_tokens': source_tokens, 'assistant_target_tokens': target_tokens,
                     'training_forward_tokens': total_tokens,
                     'development_selection_forward_examples': dev_examples,
                     'development_selection_forward_tokens': dev_tokens,
                     'all_training_allocation_forward_tokens': total_tokens + dev_tokens,
                     'max_model_sequence_tokens': max_sequence,
                     'independent_base_initialisations': 1,
                     'required_classification_targets': presentations * (2 + len(condition.get('predicate_labels', []))) if group == 'C' and 'predicate_labels' in condition else None,
                     'timing_and_memory_measured': False}
        evaluations = []; development = []
        eval_splits = ['biored/test', 'bc8/bc8'] + (['biored/dev'] if condition.get('development_artifacts') else [])
        for split in eval_splits:
            n = counts[split]
            if group in ('A', 'B'):
                stat = qe[(cell, split)]['input']; require(stat['count'] == n, 'Evaluation token population differs')
                input_tokens = stat['total']; maximum = stat['max']
                cap = runtime.get('max_new_tokens')
                require(cap is None or type(cap) is int and cap > 0, 'Invalid generation bound')
                output_bound = n * cap if cap is not None else None
                forward_tokens = input_tokens
            else:
                stat = enc[split]['input']; processed = enc[split]['processed_tokens_with_window_overlap']
                require(stat['count'] == processed['count'] == n, 'Encoder evaluation population differs')
                input_tokens = stat['total']; maximum = sci['window_length']
                forward_tokens = processed['total']; output_bound = 0
            target_rows = development if split == 'biored/dev' else evaluations
            target_rows.append({'split': split, 'examples': n, 'input_tokens': input_tokens,
                                'processed_input_tokens': forward_tokens, 'max_model_input_tokens': maximum,
                                'output_tokens_bound': output_bound, 'actual_generated_output_tokens': None,
                                'neural_generation': group != 'C'})
        rows.append({'condition_id': condition['condition_id'], 'group': group, 'granularity': cell,
                     'configuration_sha256': digest(cfg), 'training': train, 'formal_evaluation': evaluations,
                     'development_reporting_evaluation': development,
                     'encoder_token_basis': 'full_source_plus_condition_schema' if encoder_by_condition is not None else 'legacy_encoder_receipt',
                     'automatic_execution_authorised': False})
    totals = {}
    for group in ('A', 'B', 'C'):
        selected = [r for r in rows if r['group'] == group]; trains = [r['training'] for r in selected if r['training']]
        ev = [e for r in selected for e in r['formal_evaluation']]
        dev = [e for r in selected for e in r['development_reporting_evaluation']]
        totals[group] = {'conditions': len(selected), 'training_conditions': len(trains), 'formal_evaluation_conditions': len(ev),
                         'training_examples': sum(t['training_examples'] for t in trains),
                         'optimizer_steps': sum(t['optimizer_steps'] for t in trains),
                         'training_allocation_forward_tokens': sum(t['all_training_allocation_forward_tokens'] for t in trains),
                         'development_selection_forward_examples': sum(t['development_selection_forward_examples'] for t in trains),
                         'development_reporting_examples': sum(e['examples'] for e in dev),
                         'development_reporting_processed_input_tokens': sum(e['processed_input_tokens'] for e in dev),
                         'development_reporting_output_tokens_bound': sum(e['output_tokens_bound'] for e in dev) if all(e['output_tokens_bound'] is not None for e in dev) else None,
                         'formal_evaluation_examples': sum(e['examples'] for e in ev),
                         'formal_evaluation_processed_input_tokens': sum(e['processed_input_tokens'] for e in ev),
                         'formal_evaluation_output_tokens_bound': sum(e['output_tokens_bound'] for e in ev) if all(e['output_tokens_bound'] is not None for e in ev) else None}
    return {'format': 'formal-expected-workload-v2', 'matrix_sha256_canonical': digest(matrix),
            'dataset_manifest_sha256_canonical': digest(dataset), 'token_statistics_sha256_canonical': digest(token_statistics),
            'conditions': rows, 'totals': totals, 'all_timings_pending_measurement': True,
            'canonical_resource_workload_note': 'Before formal authorisation, bind these complete counts including C development forwards to ResourceLedger units; no registration/reservation is performed here.'}


def validate_formal_binding(plan, refs, *, now=None):
    """Pure gate: historical profiling approvals cannot enable formal execution."""
    require(plan.get('contract') == 'bp1-execution/v1' and plan.get('formal_contract') == VERSION,
            'Formal execution contract missing')
    require(plan.get('executable') is True and plan.get('synthetic') is False, 'Formal execution disabled')
    approval = refs['approval']; validate_approval(approval, now=now)
    require(approval.get('production_purpose') == 'formal' and approval.get('workload_scope') == 'formal_three_groups',
            'Profiling/preparation approval does not authorise formal experiments')
    require(approval.get('phase_authorisation') == 'explicit_new_execution_phase', 'New formal phase approval required')
    require(approval.get('ledger_path') == CANONICAL_LEDGER == refs['profile'].get('ledger_path'),
            'Noncanonical resource ledger')
    binding = plan['formal_binding']; require(binding == approval.get('formal_binding'), 'Formal approval identity differs')
    for key in ('protocol_sha256', 'matrix_sha256', 'dataset_sha256', 'environment_sha256'):
        require(HEX64.fullmatch(binding.get(key, '')) is not None, 'Incomplete scientific execution binding')
    from schema_study.design.joint_contract import identity
    require(identity(refs['protocol']['protocol']) == refs['protocol']['sha256'] == binding['protocol_sha256'],
            'Formal protocol changed')
    for key in ('matrix', 'dataset', 'environment'):
        require(plan['formal_refs'][key]['sha256'] == binding[key+'_sha256'], 'Formal bound file changed: '+key)
    matrix = refs['matrix']
    require(isinstance(matrix, list) and len({x['condition_id'] for x in matrix}) == len(matrix)
            and {x['group'] for x in matrix} == {'A', 'B', 'C'}, 'Invalid complete formal matrix')
    require(all(x['protocol_sha256'] == binding['protocol_sha256'] for x in matrix), 'Matrix protocol differs')
    require(refs['dataset']['protocol_sha256'] == binding['protocol_sha256'], 'Dataset protocol differs')
    require(plan['repository_commit'] == refs['proposal']['identity']['repository_commit'], 'Code binding differs')
    require(plan['resource_identity'] == refs['proposal']['identity'], 'Resource identity differs')
    require(plan['execution_id'] == refs['proposal']['execution_id'], 'Execution proposal differs')
    require(plan['output_dir'] == refs['proposal']['output_destination'], 'Output destination differs')
    require(plan['resources']['walltime_seconds'] == refs['proposal']['walltime_seconds'], 'Walltime proposal differs')
    require(plan['resources']['gpus'] == refs['proposal']['gpus'] == 1, 'Single BP1 device required')
    from schema_study.execution.runtime_binding import profile_resources
    require(plan['resources'] == profile_resources(refs['profile'], plan['mode'], plan.get('gpu_profile')),
            'Resources differ from verified BP1 profile')
    from schema_study.execution.resource_contract import validate_profile, bind_workload
    validate_profile(approval, refs['profile']); bind_workload(approval, refs['proposal'], refs['workload'])
    require(timestamp(now or utc_now()) < timestamp(plan['expires_at']) <= timestamp(approval['valid_until']), 'Execution expired')
    if 'safe_exit' in plan:
        require(plan['safe_exit']==approval.get('safe_exit') and 600<=plan['safe_exit']['publication_seconds']<=900,'Unbound safe-exit policy')
    for option in ('qwen_inference_reuse','encoder_evaluation_reuse'):
        require(plan.get(option)==approval.get(option),'Unbound accepted execution option: '+option)
    conditions = plan.get('formal_conditions')
    require(isinstance(conditions, list) and conditions, 'No formal conditions')
    require(len({(x['condition_id'], x['mode'], x.get('split')) for x in conditions}) == len(conditions),
            'Duplicate condition/operation/split in allocation')
    for item in conditions:
        require(item['group'] in ('A', 'B', 'C') and item['mode'] in ('train', 'evaluate'), 'Invalid formal operation')
        require(not (item['group'] == 'A' and item['mode'] == 'train'), 'Zero-shot cannot train')
        require(HEX64.fullmatch(item['condition_sha256']) and HEX64.fullmatch(item['config_sha256']), 'Condition/config unbound')
        require(item['condition_id'] in {x['condition_id'] for x in matrix}, 'Condition absent from canonical matrix')
    require(conditions == approval.get('formal_conditions'), 'Formal conditions not explicitly approved')
    return plan


PREPARED_CONDITION_METADATA = {'bundle', 'splits', 'training_split', 'evaluation_splits', 'gold_input',
                               'few_shot_examples', 'materialized_shared_database'}


def canonical_condition(condition):
    """Remove only non-scientific prepared-bundle metadata from paired receipts."""
    return {k:v for k,v in condition.items() if k not in PREPARED_CONDITION_METADATA}


def execution_inputs(spec, refs):
    """Resolve exact condition/config/asset inputs before any model can load."""
    manifest = read_bound(spec['condition_ref']); config = read_bound(spec['config_ref'])
    canonical = next((x for x in refs['matrix'] if x['condition_id'] == spec['condition_id']), None)
    require(canonical is not None, 'Condition outside formal matrix')
    extras = PREPARED_CONDITION_METADATA
    require(isinstance(manifest, dict) and set(canonical) <= set(manifest) <= set(canonical) | extras
            and all(manifest.get(k) == v for k, v in canonical.items()), 'Condition differs from canonical matrix')
    if 'bundle' in manifest:
        require(manifest['bundle'] == spec['bundle_ref'], 'Prepared condition bundle differs')
    if 'splits' in manifest:
        require(set(manifest['splits']) == set(refs['dataset']['counts'])
                and all(manifest['splits'][s]['examples'] == n for s, n in refs['dataset']['counts'].items()),
                'Prepared condition split coverage differs')
    for key, expected in [('training_split', None if canonical['group'] == 'A' else 'biored/train'),
                          ('evaluation_splits', ['biored/test', 'bc8/bc8']), ('gold_input', False), ('few_shot_examples', 0)]:
        if key in manifest:
            require(manifest[key] == expected, 'Prepared condition metadata changed: '+key)
    if 'materialized_shared_database' in manifest:
        require(manifest['materialized_shared_database'] == refs['dataset']['database']['path'],
                'Prepared condition database differs')
    condition = copy.deepcopy(canonical)
    require(digest(condition) == spec['condition_sha256'] and digest(config) == spec['config_sha256'],
            'Condition/config content binding differs')
    schema = refs['dataset']['schema']
    entities = next(x['categories'] for x in schema['levels'] if x['level_id'] == condition['entity_level'])
    predicates = next(x['categories'] for x in schema['predicate_levels'] if x['level_id'] == condition['predicate_level'])
    require(condition['entity_labels'] == [x['label'] for x in entities]
            and condition['predicate_labels'] == [x['label'] for x in predicates], 'Runtime label order changed')
    require(spec['bundle_ref'] == refs['_manifest_refs']['dataset'], 'Runtime bundle differs from approved dataset')
    require(spec['data_identity'] == refs['_formal_binding']['dataset_sha256'], 'Runtime data identity differs')
    from schema_study.extraction.joint_extraction import validate_configuration
    validate_configuration(config, condition['group'], executing=True)
    verify_checkpoint_receipts(spec, condition, config)
    hardware = read_bound(spec['hardware_ref'])
    require(hardware.get('status') == 'VALIDATED' and hardware.get('synthetic') is False
            and hardware.get('configuration_sha256') == digest(config)
            and hardware.get('group') == condition['group']
            and hardware.get('environment_sha256') == refs['_formal_binding']['environment_sha256']
            and hardware.get('operation') == spec['mode'], 'Hardware acceptance absent or differs')
    require(HEX64.fullmatch(hardware.get('evidence_sha256', '')) and str(hardware.get('job_id', '')).isdigit(),
            'Hardware acceptance lacks real allocation evidence')
    assets = read_bound(spec['asset_receipt_ref'])
    paths = spec['paths']
    require(assets['revision'] == paths['revision'] == condition['model_revision']
            and assets['model_root'] == paths['model'] and assets['tokenizer_root'] == paths['tokenizer'],
            'Model/tokenizer asset paths or revision differ')
    require(assets.get('status') == 'VERIFIED' and assets.get('files'), 'Verified asset receipt absent')
    for item in assets['files']:
        require(Path(item['path']).is_absolute() and file_hash(item['path']) == item['sha256'], 'Model/tokenizer file changed')
    return condition, config


def verify_adapter_export(spec, final, acceptance, completion, binding):
    """Require a fresh tensor readback tied to this exact supervised fit."""
    root = Path(spec['checkpoint'])
    require(root.is_absolute() and root.resolve() == root and
            spec['checkpoint_ref']['path'] == str(root / 'FINAL_MODEL.json'),
            'Noncanonical adapter export')
    training_ref = acceptance.get('training_acceptance_ref')
    training = read_bound(training_ref)
    header = final['source_header']
    require(training.get('status') == 'PASSED' and training.get('synthetic') is False
            and training.get('binding') == header.get('binding') == binding
            and training.get('completion_ref') == spec['completion_ref']
            and training.get('training_config_ref') == spec['training_configuration_ref']
            and final['selection_evidence'] == [spec['completion_ref'], training_ref],
            'Adapter selection evidence differs')
    require(header.get('synthetic') is False and header.get('epoch') == 1 and header.get('cursor') == 0
            and training['steps'] == header['step'] == header['total_steps'] == completion['total_steps'] == 1171
            and training['presentations'] == 18725 and training['checkpoint'] == final['source_checkpoint']
            and completion['selected_checkpoint'] == final['source_checkpoint'],
            'Adapter was not selected at the complete supervised horizon')
    inventory = training['checkpoint_inventory']
    require(Path(inventory['path']) == Path(final['source_checkpoint']) / 'files.json'
            and inventory['sha256'] == final['source_files_sha256']
            and read_bound(inventory) == final['source_files']
            and file_hash(Path(final['source_checkpoint']) / 'header.json') == final['source_files']['header.json']
            and json.loads((Path(final['source_checkpoint']) / 'header.json').read_text()) == header,
            'Wrong training inventory')
    exported = {k:v for k,v in final['source_files'].items() if k.startswith('adapter/')}
    require({'adapter/adapter_config.json','adapter/adapter_model.safetensors'} <= set(exported)
            and exported == final['files'] and acceptance.get('all_tensors_equal') is True
            and acceptance.get('tensor_count') == training['adapter_tensors'] == 504
            and training.get('all_adapter_tensors_finite') is True
            and training.get('adapter_precision') == 'float32', 'Wrong adapter readback')


def verify_checkpoint_receipts(spec, condition, configuration):
    """Pin prior weights to the exact files manifest in this formal approval.

    A self-consistent checkpoint inventory alone is not an authority. These
    reference hashes are part of the exact approved formal_conditions payload.
    The model executor subsequently hashes every declared payload before loading.
    """
    mode, group = spec['mode'], condition['group']
    if mode == 'train':
        require(spec.get('checkpoint') is None, 'Training cannot carry an evaluation adapter/checkpoint')
        path_value = spec.get('resume'); reference = spec.get('resume_checkpoint_ref')
        if path_value is None:
            require(reference is None, 'Fresh training cannot carry a resume receipt')
            return
    elif group in ('B', 'C'):
        path_value = spec.get('checkpoint'); reference = spec.get('checkpoint_ref')
        require(path_value is not None, 'Supervised evaluation requires a selected checkpoint')
    else:
        require(spec.get('checkpoint') is None and spec.get('checkpoint_ref') is None,
                'Zero-shot must not carry learned checkpoints')
        return
    require(isinstance(path_value, (str, Path)) and Path(path_value).is_absolute(), 'Absolute checkpoint path required')
    root = Path(path_value).resolve()
    if mode == 'evaluate' and (root/'FINAL_MODEL.json').exists():
        from schema_study.preservation.checkpoint_retention import inspect_final
        require(isinstance(reference,dict) and Path(reference.get('path','')).resolve()==root/'FINAL_MODEL.json',
                'Final export requires an exact approved manifest reference')
        final=read_bound(reference)
        require(inspect_final(root)==final and final.get('synthetic') is False, 'Final export bytes differ or are synthetic')
        from schema_study.extraction.joint_extraction import checkpoint_training_binding
        expected=checkpoint_training_binding(condition,configuration,spec['data_identity'],read_bound(spec['training_configuration_ref']) if spec.get('training_configuration_ref') else None)
        require(final['binding']==expected, 'Final export condition differs')
        acceptance=read_bound(spec.get('final_acceptance_ref'))
        require(acceptance.get('status')=='PASSED' and acceptance.get('synthetic') is False
                and acceptance.get('fresh_process') is True and acceptance.get('binding')==expected
                and acceptance.get('final_manifest_ref')==reference, 'Final model readback not accepted')
        completion=read_bound(spec.get('completion_ref'))
        require(completion.get('status')=='completed' and completion.get('binding')==expected
                and Path(completion['selected_checkpoint']).resolve()==Path(final['source_checkpoint']).resolve(),
                'Final model differs from completed training selection')
        if group == 'B' and condition.get('predicate_level') in ('P0', 'P1', 'P2'):
            verify_adapter_export(spec, final, acceptance, completion, expected)
        return
    require(isinstance(reference, dict) and Path(reference.get('path', '')).resolve() == root/'files.json',
            'Checkpoint receipt does not bind this exact checkpoint directory')
    files = read_bound(reference)
    required = {'header.json', 'training_state.pt'} | ({'model.pt'} if group == 'C'
                else {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json'})
    require(isinstance(files, dict) and required <= set(files), 'Approved checkpoint manifest lacks required payloads')
    for name, value in files.items():
        require(isinstance(name, str) and not Path(name).is_absolute() and (root/name).resolve().is_relative_to(root)
                and isinstance(value, str) and HEX64.fullmatch(value), 'Unsafe checkpoint manifest entry')
    require(file_hash(root/'header.json') == files['header.json'], 'Checkpoint header differs from approved manifest')
    header = json.loads((root/'header.json').read_text())
    require(header.get('synthetic',False) is False, 'Synthetic checkpoint cannot enter formal execution')
    from schema_study.extraction.joint_extraction import checkpoint_training_binding
    expected = checkpoint_training_binding(condition,configuration,spec['data_identity'],read_bound(spec['training_configuration_ref']) if spec.get('training_configuration_ref') else None)
    require(header.get('format') == 'formal-three-track-checkpoint-v2' and header.get('binding') == expected
            and header.get('resume_boundary') == 'completed_optimizer_step', 'Checkpoint scientific identity/boundary differs')
    if mode == 'evaluate':
        completion = read_bound(spec.get('completion_ref'))
        require(completion.get('status') == 'completed' and completion.get('binding') == expected
                and isinstance(completion.get('selected_checkpoint'), str)
                and Path(completion['selected_checkpoint']).resolve() == root,
                'Evaluation checkpoint is not the approved completed training selection')


_TOKEN = object()


class FormalRuntimeGate:
    """Short-lived callable capability, created only inside a claimed ledger context."""
    def __init__(self, token, plan, refs, ledger, job_id):
        require(token is _TOKEN, 'Runtime gate must be supplied by the canonical claimed context')
        self.plan, self.refs, self.ledger, self.job_id = plan, refs, ledger, job_id
        self.active = True
        self.current_spec = None

    def select_condition(self, spec):
        require(self.active and spec in self.plan['formal_conditions'], 'Condition outside active allocation')
        self.current_spec = copy.deepcopy(spec)

    def __call__(self, condition, mode, config):
        require(self.active, 'Runtime claim has ended')
        validate_approval(self.refs['approval'])
        require(timestamp(utc_now()) < timestamp(self.plan['expires_at']), 'Allocation execution grant expired')
        cid = condition['condition_id']
        matches = [x for x in self.plan['formal_conditions'] if x == self.current_spec
                   and x['condition_id'] == cid and x['mode'] == mode]
        require(len(matches) == 1, 'Condition outside allocation approval')
        bound = matches[0]
        require(bound['group'] == condition['group'] and bound['condition_sha256'] == digest(condition)
                and bound['config_sha256'] == digest(config), 'Runtime condition/config changed')
        self.ledger.check_runtime_claim(self.plan['execution_id'], self.job_id,
            manifest_sha256=self.plan.get('_manifest_sha256'),
            dependencies=list(self.refs.get('_manifest_refs',{}).values())+([self.plan['_manifest_ref']] if self.plan.get('_manifest_ref') else []))
        return {'authorised': True, 'reservation_id': self.plan['reservation_id'], 'allocation_verified': True,
                'identity_sha256': digest(self.plan['formal_binding']), 'execution_id': self.plan['execution_id'],
                'condition_id': cid, 'job_id': self.job_id}


def validate_allocation_with_evidence(plan, job, diagnostics, environment, manifest_sha256, approved_root):
    """Persist the allowlisted probe before any CUDA/device rejection; never relax it."""
    from schema_study.execution.bp1_execution import allocation_check
    output = Path(plan['output_dir']).resolve()
    root = Path(approved_root).resolve()
    require(root in output.parents, 'Diagnostic output outside approved root')
    evidence_dir = output.with_name(output.name + '.preflight')
    require(not evidence_dir.exists() and not evidence_dir.is_symlink(), 'Existing allocation evidence')
    evidence_dir.mkdir(parents=True, exist_ok=False)
    record = {'job': job, 'diagnostics': diagnostics, 'manifest_sha256': manifest_sha256,
              'hardware_acceptance': 'pending', 'model_loaded': False}
    destination = evidence_dir / 'allocation.PRIVATE.json'
    atomic_json(destination, record)
    try:
        require(diagnostics.get('cuda_init', {}).get('success') is True, 'CUDA runtime unavailable')
        allocation_check(plan, job, environment, diagnostics['devices'])
    except Exception as error:
        record.update(hardware_acceptance='rejected', error_type=type(error).__name__, error=str(error))
        atomic_json(destination, record)
        raise
    record['hardware_acceptance'] = 'accepted'
    atomic_json(destination, record)
    return destination


@contextmanager
def formal_runtime_context(manifest_path):
    """The only real gate constructor. No reservation/submission/retry occurs here.

    This is intentionally dormant until a separate formal phase is approved,
    registered, reserved, submitted once and bound by ResourceLedger.
    """
    path = Path(manifest_path); plan = json.loads(path.read_text())
    plan['_manifest_sha256']=file_hash(path)
    plan['_manifest_ref']={'path':str(path),'sha256':plan['_manifest_sha256']}
    require(plan.get('executable') is True and plan.get('formal_contract') == VERSION, 'Formal execution disabled')
    from schema_study.execution.site_paths import require_configured
    require_configured(CANONICAL_LEDGER)
    from schema_study.preservation.storage_readiness import require_runtime_storage
    require_runtime_storage(plan.get('storage_binding'))
    refs = {name: read_bound(ref) for name, ref in plan['formal_refs'].items()}
    validate_formal_binding(plan, refs)
    require(plan['storage_binding']['envelope_ref']==refs['approval'].get('storage_envelope_ref'),
            'Storage envelope is not bound by the canonical formal approval')
    refs['_manifest_refs'] = plan['formal_refs']; refs['_formal_binding'] = plan['formal_binding']
    require(Path(sys.executable).absolute() == Path(plan['python']).absolute(), 'Wrong Python executable')
    repository = Path(plan['repository']).resolve()
    require(subprocess.check_output([plan['git_executable'], '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
            == plan['repository_commit'], 'Repository commit changed')
    require(not subprocess.check_output([plan['git_executable'], '-C', str(repository), 'status', '--porcelain', '--untracked-files=all'], text=True),
            'Execution checkout is not clean')
    require(all(os.environ.get(k) == '1' for k in ('PYTHONNOUSERSITE', 'PYTHONDONTWRITEBYTECODE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')),
            'Offline isolated environment required')
    job_id = os.environ.get('SLURM_JOB_ID', ''); require(job_id.isdigit(), 'Running Slurm allocation required')
    from schema_study.execution.resource_ledger import ResourceLedger
    from schema_study.execution.slurm_accounting import SlurmAccounting
    ledger = ResourceLedger(CANONICAL_LEDGER, refs['approval'], refs['profile'], refs['workload'])
    accounting = SlurmAccounting(refs['profile'])
    snapshot = accounting.snapshot(since=ledger.accounting_since(), user=refs['profile']['user'])
    with ledger.claim_existing_reservation(plan['execution_id'], file_hash(path), job_id, snapshot):
        from schema_study.execution.bp1_execution import slurm_fields, allocation_check, scheduler_allocation_check
        job = slurm_fields(subprocess.check_output([refs['profile']['scheduler_executables']['scontrol'], 'show', 'job', job_id, '-o'], text=True))
        scheduler_allocation_check(plan, job, dict(os.environ))
        from schema_study.execution.allocation_time import AllocationTime
        from schema_study.execution.bp1_execution import time_seconds
        allocation_time=AllocationTime(time_seconds(job['TimeLimit'])-time_seconds(job['RunTime']),plan.get('safe_exit',{}).get('publication_seconds',900))
        from schema_study.execution.scientific_environment import verify_runtime, verify_large_binaries
        # Bind isolated quantization before verify_runtime imports Transformers/PEFT.
        groups = {x['group'] for x in plan['formal_conditions']}
        if groups & {'A', 'B'}:
            from schema_study.execution.quantization_environment import activate_bitsandbytes
            activate_bitsandbytes(refs['quantization'])
        if groups & {'B', 'C'}:
            from schema_study.execution.encoder_validation import deterministic_execution
            deterministic_execution()
        core = verify_runtime(refs['environment'])
        from schema_study.execution.cuda_probe import probe
        diagnostics = probe(tensor_test=False)
        validate_allocation_with_evidence(plan, job, diagnostics, dict(os.environ), file_hash(path), refs['approval']['output_root'])
        verify_large_binaries(core)
        database = refs['dataset']['database']
        require(Path(database['path']).is_absolute() and file_hash(database['path']) == database['sha256'],
                'Canonical dataset database changed')
        output = Path(plan['output_dir']).resolve(); approved_root = Path(refs['approval']['output_root']).resolve()
        require(approved_root in output.parents and not output.exists() and repository not in output.parents, 'Fresh isolated output required')
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output/'runtime_allocation.PRIVATE.json', {'job': job, 'diagnostics': diagnostics, 'manifest_sha256': file_hash(path)})
        gate = FormalRuntimeGate(_TOKEN, plan, refs, ledger, job_id)
        gate.allocation_time=allocation_time
        try: yield gate
        finally: gate.active = False


def submission_argv(plan, profile, *, repository, manifest, logs):
    """Render a non-submitting syntax-check command; never call sbatch here."""
    require(plan.get('formal_contract') == VERSION and plan.get('executable') is False, 'Only disabled preparation scripts are rendered')
    require(profile.get('verified') is True and profile.get('ledger_path') == CANONICAL_LEDGER, 'Verified BP1 profile required')
    from schema_study.execution.runtime_binding import profile_resources
    r = plan['resources']; require(r == profile_resources(profile, plan['mode'], plan.get('gpu_profile')), 'Unverified resource request')
    require(r['gpus'] == r['nodes'] == r['tasks'] == 1, 'Single BP1 allocation required')
    require(re.fullmatch(r'gpu:[A-Za-z0-9_.-]+:1', r['gres']), 'Typed GPU/MIG request required')
    require(r['walltime_seconds'] > 0 and r['walltime_seconds'] % 60 == 0 and r['cpus'] > 0 and r['memory_mib'] > 0, 'Invalid resource request')
    paths = list(map(Path, (repository, manifest, logs)))
    require(all(p.is_absolute() for p in paths), 'Absolute execution paths required')
    require(paths[0] not in paths[2].parents and paths[0] != paths[2], 'Logs must remain outside checkout')
    require(Path(profile['scheduler_executables']['sbatch']).is_absolute(), 'Pinned BP1 sbatch required')
    argv = [profile['scheduler_executables']['sbatch'], '--test-only', '--nodes=1', '--ntasks=1', '--no-requeue', '--export=NIL',
            '--signal=B:USR1@60', '--chdir='+str(paths[0]), '--output='+str(paths[2]/'%x-%j.out'), '--error='+str(paths[2]/'%x-%j.err')]
    for key, val in [('account', r['account']), ('partition', r['partition']), ('qos', r['qos']), ('gres', r['gres']),
                     ('cpus-per-task', r['cpus']), ('mem', str(r['memory_mib'])+'M'), ('time', r['walltime_seconds']//60)]:
        argv.append('--'+key+'='+str(val))
    return argv + [str(paths[0]/'scripts/slurm/experiment_runtime.sbatch'), str(paths[1])]


def resource_snapshot(ledger):
    """Read canonical accounting, preserving original settled/reserved amounts."""
    values = ledger.summary()
    return {'source': 'canonical ResourceLedger.summary', 'ledger_path': str(ledger.path),
            'captured_at': utc_now(), **values,
            'accounting_definition': 'Slurm ElapsedRaw × allocated gres/gpu count; generic/typed GPU TRES are not added',
            'physical_gpu_equivalent_seconds': None, 'physical_gpu_conversion': 'requires platform evidence; no assumed MIG fraction'}


def main():
    parser = argparse.ArgumentParser(description='Disabled-by-default formal BP1 runtime; never submits jobs')
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.manifest.read_text())
    require(plan.get('executable') is True, 'Formal preparation is not execution authorisation')
    with formal_runtime_context(args.manifest) as gate:
        from schema_study.extraction.joint_extraction import run_condition
        def stop(signum, frame): gate.allocation_time.request_stop()
        signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGUSR1, stop)
        for spec in plan['formal_conditions']:
            condition, config = execution_inputs(spec, gate.refs)
            gate.select_condition(spec)
            output = Path(plan['output_dir'])/digest([spec['condition_id'], spec['mode'], spec.get('split'), spec.get('partition')])
            result=run_condition(spec['bundle_ref']['path'], condition, config, spec['paths'], output, gate,
                          mode=spec['mode'], split=spec.get('split'), data_identity=spec['data_identity'],
                          checkpoint=spec.get('checkpoint'), resume=spec.get('resume'), partition=spec.get('partition'), stop_after_step=spec.get('stop_after_step'),segment=spec.get('segment'),training_configuration=read_bound(spec['training_configuration_ref']) if spec.get('training_configuration_ref') else None)
            if result.get('status','').startswith('paused_'):break


if __name__ == '__main__':
    main()
