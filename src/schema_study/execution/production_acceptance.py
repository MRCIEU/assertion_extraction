"""Exact paired output acceptance; performance and numerical diagnostics stay separate."""
import math
from schema_study.execution.resource_contract import digest, require

MODES = ('uncached_b1', 'uncached_b2', 'prefix_b1')
CACHE_KEYS = ('model', 'adapter', 'tokenizer', 'precision', 'attention', 'positions',
              'rope', 'environment', 'model_epoch')
EXACT = ('generated_ids', 'raw_output', 'eos_token_ids', 'finish_reason',
         'output_complete', 'prediction', 'status', 'execution_status', 'input_tokens')


def cache_identity(execution, epoch):
    require(execution.get('adapter') not in (None, '', 'UNTRAINED_SHARED_ADAPTER'), 'Actual adapter identity required')
    require(isinstance(epoch, str) and epoch, 'Immutable model epoch required')
    return {**{k: execution[k] for k in ('model', 'adapter', 'tokenizer', 'environment')},
            'precision': 'bf16', 'attention': 'sdpa', 'positions': 'absolute_0_to_n_minus_1',
            'rope': 'frozen_qwen3_no_scaling', 'model_epoch': epoch}


def compare_pairs(reference, candidate, *, expected_ids, mode, identity, measurements,
                  synthetic, numerical_diagnostics=None):
    # Loader comparisons reuse exact-output checks without adding an execution backend.
    require(mode in (*MODES[1:], 'direct_loader_b1'), 'Only optimized modes need paired acceptance')
    require(all(identity.get(k) for k in CACHE_KEYS), 'Incomplete cache identity')
    require(len(set(expected_ids)) == len(expected_ids) > 0, 'Duplicate or empty comparison population')
    for rows in (reference, candidate):
        require([r['request_id'] for r in rows] == expected_ids, 'Paired population/order changed')
        for r in rows:
            require(all(k in r for k in EXACT), 'Missing actual output evidence')
            require(isinstance(r['generated_ids'], list) and r['generated_ids'], 'Actual tokens absent')
            require(r['eos_token_ids'] and r['execution_status'] == 'completed', 'Backend did not complete')
    differences = []
    for a, b in zip(reference, candidate):
        # Resource allocation and backend mode may differ; scientific inputs may not.
        for k in ('prompt_sha256', 'condition', 'schema_id', 'population_id'):
            require(a[k] == b[k], 'Comparison scientific binding differs')
        ignore = {'resource_record_id', 'production_mode'}
        require({k:v for k,v in a['execution'].items() if k not in ignore} ==
                {k:v for k,v in b['execution'].items() if k not in ignore}, 'Paired execution/input token identity differs')
        changed = [k for k in EXACT if a[k] != b[k]]
        if changed:
            differences.append({'request_id': a['request_id'], 'fields': changed})
    measured = all(type(measurements.get(k)) in (int,float) and math.isfinite(measurements[k]) and measurements[k] >= 0 for k in
                   ('reference_runtime_seconds','candidate_runtime_seconds',
                    'reference_peak_allocated_bytes','candidate_peak_allocated_bytes',
                    'prefix_build_seconds','cache_copy_seconds'))
    return {'version': 'production-paired-acceptance-v1', 'mode': mode,
            'cache_identity': identity, 'expected_ids_sha256': digest(expected_ids),
            'reference_sha256': digest(reference), 'candidate_sha256': digest(candidate),
            'synthetic': synthetic, 'exact_outputs_equal': not differences,
            'accepted': not synthetic and not differences and measured, 'differences': differences,
            'performance_observations_complete': measured,
            'measurements': measurements, 'numerical_diagnostics': numerical_diagnostics,
            'numerical_changes_without_output_changes': bool(numerical_diagnostics) and not differences,
            'f1_equivalence_is_insufficient': True}


def require_mode_acceptance(mode, identity, receipt):
    require(mode in MODES, 'Unknown production mode')
    if mode == 'uncached_b1':
        return
    require(receipt is not None and receipt.get('version') == 'production-paired-acceptance-v1', 'Paired evidence missing')
    require(receipt.get('accepted') is True and receipt.get('synthetic') is False
            and receipt.get('exact_outputs_equal') is True and not receipt.get('differences'), 'Mode not accepted')
    require(receipt.get('mode') == mode and receipt.get('cache_identity') == identity, 'Acceptance belongs to another mode/model/adapter/environment')
