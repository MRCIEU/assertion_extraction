"""Approved, durable CPU certainty sanity followed by serial inventory waves.

No imports of neural libraries before the existing guarded encoder runner.
CPU reservations are a conservative work-package cap, not a GPU resource ledger.
"""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from schema_study.execution.bp1_execution import allocation_check, slurm_fields, time_seconds
from schema_study.semantics.semantic_evaluation import CERTAINTY_PROTOCOL, MeasurementCache, cache_key, certainty_result, run_encoder_cpu, stable_hash

VERSION = 'wp-sem-certainty-durable/1'
COUNTS = {'sanity': 8, 'unique_inputs': 11071, 'occurrences': 11103, 'padded_tokens': 664260}
SANITY_ROWS_HASH = 'b5952f874a44284054f1f5fb134858412e5627c16d877519b98a2de6378e7f94'
ACCEPTANCE = {
    'version': 'certainty-application-sanity/1',
    'finite_raw_outputs': True, 'clipping': False,
    'original_preprocessing': 'right-pad-to-60; original truncation; no attention mask',
    'strict_orderings': [['direct', 'hedged'], ['direct', 'uncertain']],
    'other_cases': 'retain raw values without invented numeric targets',
    'out_of_range': 'retain and flag; not alone a failure',
    'critical_failure': 'stop inventory; no calibration or automatic retry',
    'general_biomedical_validity_established': False,
}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def _json(path):
    return json.loads(Path(path).read_text())


def _ref(ref):
    path = Path(ref['path'])
    if not path.is_absolute() or not path.is_file() or file_sha(path) != ref['sha256']:
        raise ValueError('Private immutable input reference changed')
    return path


def _rows(ref):
    path = _ref(ref)
    opener = gzip.open if path.name.endswith('.gz') else open
    with opener(path, 'rt') as handle:
        if '.jsonl' in path.name:
            return [json.loads(line) for line in handle if line.strip()]
        value = json.load(handle)
    return value[ref['rows_key']] if ref.get('rows_key') else value


def package_scope(package):
    return stable_hash({k: v for k, v in package.items() if k != 'approval'})


def validate_package(package, *, require_approval=True, check_repository=True):
    if package.get('version') != VERSION or package.get('counts') != COUNTS or package.get('interpretation') != ACCEPTANCE:
        raise ValueError('Fixed certainty scope or interpretation differs')
    r = package['resources']
    if (type(r['cpus']) is not int or not 1 <= r['cpus'] <= 4 or
        not 1 <= r['memory_mib'] <= 16384 or r['sanity_walltime_seconds'] != 1200 or
        not 180 <= r['wave_walltime_seconds'] <= 3600 or
        not 1 <= r['max_cpu_seconds'] <= 115200 or r['max_concurrent_jobs'] != 1):
        raise ValueError('CPU scope exceeds approved serial package ceiling')
    root, repo = Path(package['root']).resolve(), Path(package['repository']).resolve()
    approved = Path(package['approved_root']).resolve()
    if not Path(package['root']).is_absolute() or approved not in root.parents or repo == root or repo in root.parents:
        raise ValueError('Output must be private approved storage outside repository')
    cache = Path(package['cache_path']).resolve()
    if not Path(package['cache_path']).is_absolute() or approved not in cache.parents:
        raise ValueError('Private measurement cache must be in approved storage')
    if set(package['environment_versions']) != {'torch', 'transformers', 'tokenizers', 'numpy'}:
        raise ValueError('Four exact encoder distribution versions required')
    for name in ('python_executable', 'git_executable'):
        if not Path(package[name]).is_absolute(): raise ValueError('Absolute runtime path required')
    scheduler = package['scheduler']
    for name in ('sbatch', 'scontrol', 'sacct'):
        if not Path(scheduler[name]).is_absolute(): raise ValueError('Absolute scheduler path required')
    for name in ('partition', 'account', 'qos'):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', scheduler[name]): raise ValueError('Explicit CPU scheduler route required')
    assets = _json(_ref(package['assets']))
    if (assets.get('model_id') != CERTAINTY_PROTOCOL['model_id'] or
        assets.get('revision') != CERTAINTY_PROTOCOL['revision'] or
        assets.get('weight_use_verified') is not True or assets.get('institutional_transfer_verified') is not True):
        raise ValueError('Certainty assets not accepted')
    if set(assets.get('files', {})) != {'config.json', 'pytorch_model.bin', 'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json'}:
        raise ValueError('Exact five-file certainty allowlist required')
    if assets['files']['pytorch_model.bin'] != 'c8b62d7f768ca5547dcec284f79b9764882bb01bd52abee1b018cab058ed6537':
        raise ValueError('Frozen certainty checkpoint weight identity differs')
    preflight = _json(_ref(package['preflight']))
    if (preflight.get('complete') is not True or preflight.get('assets_hash') != stable_hash(assets) or
        preflight.get('environment_versions') != package['environment_versions'] or
        preflight.get('unsafe_globals') != [] or preflight.get('weights_only_required') is not True or
        preflight.get('cuda_initialized') is not False):
        raise ValueError('Safe-loading CPU preflight missing or changed')
    sanity = _rows(package['sanity'])
    if len(sanity) != 8 or stable_hash(sanity) != SANITY_ROWS_HASH or preflight.get('sanity_rows_hash') != SANITY_ROWS_HASH:
        raise ValueError('Original eight sanity inputs required')
    if any(row.get('synthetic') is not True for row in sanity): raise ValueError('Sanity inputs must be synthetic')
    for row in sanity: certainty_result(row, 0., full_token_count=1)
    enc = preflight.get('sanity_encoding', [])
    if len(enc) != 8 or {x['cache_key'] for x in enc} != {x['cache_key'] for x in sanity}:
        raise ValueError('Exact original sanity tokenizer evidence missing')
    if any(x.get('padded_tokens') != 60 or x.get('attention_mask_supplied') is not False or not x.get('input_ids_sha256') for x in enc):
        raise ValueError('Original predictor preprocessing not verified')
    for name in ('inventory', 'occurrences'): _ref(package[name])
    if check_repository:
        head = subprocess.check_output([package['git_executable'], '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output([package['git_executable'], '-C', str(repo), 'status', '--porcelain'], text=True).strip()
        if head != package['repository_commit'] or dirty: raise ValueError('CPU code checkout is not the exact clean approved commit')
    if require_approval:
        a = package['approval']
        if package.get('execution_enabled') is not True or a.get('state') != 'approved' or a.get('cpu_neural_execution') is not True or a.get('conditional_inventory') is not True:
            raise PermissionError('Explicit conditional sanity/inventory approval required')
        if a.get('scope_hash') != package_scope(package): raise PermissionError('Approved work-package scope changed')
        expiry = datetime.fromisoformat(a['valid_until'])
        if expiry.tzinfo is None or datetime.now(timezone.utc) >= expiry: raise PermissionError('Work-package approval expired')
        permission = _json(_ref(a['permission_receipt']))
        if permission.get('academic_use_confirmed_by_researcher') is not True:
            raise PermissionError('Researcher-confirmed academic use record missing')
    return assets, sanity, preflight


def _inventory(package):
    rows, occurrences = _rows(package['inventory']), _rows(package['occurrences'])
    if len(rows) != 11071 or len(occurrences) != 11103 or len({r['cache_key'] for r in rows}) != len(rows):
        raise ValueError('Frozen deduplicated inventory cardinality changed')
    for row in rows: certainty_result(row, 0., full_token_count=1)
    keys = {r['cache_key'] for r in rows}
    if {r['cache_key'] for r in occurrences} != keys:
        raise ValueError('Occurrence links do not cover the unchanged sentence inventory')
    if len({stable_hash(r) for r in occurrences}) != 11103:
        raise ValueError('Repeated scientific occurrence links')
    return rows


def evaluator_protocol(package, assets):
    return {**CERTAINTY_PROTOCOL, 'asset_manifest_sha256': stable_hash(assets),
            'environment_versions': package['environment_versions'],
            'execution_implementation_commit': package['repository_commit']}


def _cache_key(row, protocol):
    return cache_key('sentence_certainty', {'text': row['text']}, protocol)


def sanity_decision(rows, result, preflight):
    values = {r['cache_key']: r for r in result.get('results', [])}
    expected = {r['cache_key']: r for r in rows}
    reasons = []
    if len(values) != 8 or len(result.get('results', [])) != 8 or set(values) != set(expected):
        return {'accepted': False, 'reasons': ['incomplete_sanity'], 'interpretation': ACCEPTANCE}
    enc = {r['cache_key']: r for r in preflight['sanity_encoding']}
    by_case = {}
    for key, row in values.items():
        try:
            verified = certainty_result(expected[key], row['value'], full_token_count=row['full_token_count'])
            if any(row.get(k) != v for k, v in verified.items()): raise ValueError('Raw result contract differs')
            encoding = row['encoding']
            if encoding.get('attention_mask_supplied') is not False or encoding['full_token_count'] != enc[key]['full_token_count'] or encoding['truncated'] != enc[key]['truncated']:
                raise ValueError('Tokenizer/preprocessing evidence differs')
            by_case[expected[key]['case']] = row['value']
        except (KeyError, ValueError, TypeError, OverflowError): reasons.append('invalid_raw_output_or_encoding')
    for high, low in ACCEPTANCE['strict_orderings']:
        if high not in by_case or low not in by_case or not by_case[high] > by_case[low]:
            reasons.append('ordering_failed:' + high + '>' + low)
    if result.get('processed_input_tokens') != 480 or result.get('device') != 'cpu' or result.get('actual_batch_size') != 1:
        reasons.append('CPU_or_input_budget_mismatch')
    return {'accepted': not reasons, 'reasons': reasons, 'interpretation': ACCEPTANCE,
            'general_biomedical_validity_established': False}


def next_wave_size(remaining, throughput, load_seconds, wall_ceiling):
    """Conservative sizing from observed throughput; round actual walltime up."""
    if remaining < 1 or not math.isfinite(throughput) or throughput <= 0 or not math.isfinite(load_seconds) or load_seconds < 0:
        raise ValueError('Measured positive throughput and loading overhead required')
    capacity = math.floor(((wall_ceiling - 120) / 1.5 - load_seconds) * throughput)
    if capacity < 1: raise ValueError('Measured model load/throughput cannot fit a bounded CPU wave')
    n = min(remaining, capacity)
    wall = max(180, 60 * math.ceil((1.5 * (load_seconds + n / throughput) + 120) / 60))
    return n, min(wall, wall_ceiling)


@contextmanager
def _locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'workflow.lock').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(handle, fcntl.LOCK_UN)


def _initial_state(package):
    return {'version': VERSION, 'package_scope_hash': package_scope(package), 'status': 'ready',
            'waves': [], 'reserved_cpu_seconds': 0, 'sanity_accepted': False,
            'automatic_retry': False, 'GPU_jobs': 0}


def _state(package):
    path = Path(package['root']) / 'STATE.PRIVATE.json'
    state = _json(path) if path.exists() else _initial_state(package)
    if state['package_scope_hash'] != package_scope(package): raise ValueError('Existing workflow belongs to another approval scope')
    return state


def _save(package, state):
    atomic_json(Path(package['root']) / 'STATE.PRIVATE.json', state)


def _coverage(package, state, rows, assets):
    cache = MeasurementCache(Path(package['cache_path']))
    protocol = evaluator_protocol(package, assets)
    result = []
    terminal = state['status'] not in {'ready', 'submitted', 'running', 'sanity_passed', 'inventory_progress'}
    for row in rows:
        key = _cache_key(row, protocol); measured = cache.get(key)
        result.append({'source_cache_key': row['cache_key'], 'measurement_cache_key': key,
                       'status': 'measured' if measured is not None else 'unavailable' if terminal else 'pending',
                       'reason': None if measured is not None else state.get('stop_reason') if terminal else None})
    cache.close()
    atomic_json(Path(package['root']) / 'INVENTORY_STATUS.PRIVATE.json',
                {'inventory': package['inventory'], 'occurrences': package['occurrences'],
                 'evaluator_identity': protocol, 'rows': result,
                 'measured': sum(x['status'] == 'measured' for x in result),
                 'unavailable': sum(x['status'] == 'unavailable' for x in result),
                 'pending': sum(x['status'] == 'pending' for x in result)})


def _pending(package, rows, assets):
    cache = MeasurementCache(Path(package['cache_path']))
    protocol = evaluator_protocol(package, assets)
    result = [r for r in rows if cache.get(_cache_key(r, protocol)) is None]
    cache.close()
    return result


def _script(package, package_path, index):
    quote = shlex.quote
    return ('#!/bin/bash\nset -euo pipefail\numask 077\n'
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n'
            'export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1\n'
            'export OMP_NUM_THREADS=' + str(package['resources']['cpus']) + ' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
            'export PYTHONPATH=' + quote(str(Path(package['repository']) / 'src')) + '\n'
            'exec ' + quote(package['python_executable']) + ' ' + quote(str(Path(package['repository']) / 'scripts/run_wp_sem_certainty.py')) +
            ' execute --package ' + quote(str(package_path)) + ' --wave ' + str(index) + '\n')


def submit_next(package_path, *, dependency=None, command=subprocess.run):
    """Submit exactly once; ambiguous submission is blocked, never retried."""
    package_path = Path(package_path).resolve(); package = _json(package_path)
    assets, sanity, _ = validate_package(package)
    root = Path(package['root']); root.mkdir(parents=True, exist_ok=True)
    Path(package['cache_path']).parent.mkdir(parents=True, exist_ok=True)
    with _locked(root):
        state = _state(package)
        if state['status'] not in {'ready', 'sanity_passed', 'inventory_progress'}:
            raise ValueError('No automatic retry or duplicate live submission')
        inventory = _inventory(package)
        _coverage(package, state, inventory, assets)
        if not state['waves']:
            rows = sanity; scope = 'synthetic_sanity'; wall = package['resources']['sanity_walltime_seconds']
        else:
            if not state['sanity_accepted']: raise ValueError('Inventory requires accepted sanity')
            remaining = _pending(package, inventory, assets)
            if not remaining:
                state['status'] = 'completed'; _save(package, state); _coverage(package, state, inventory, assets)
                return {'submitted': False, 'status': 'completed'}
            count, wall = next_wave_size(len(remaining), state['measured_throughput'], state['measured_load_seconds'], package['resources']['wave_walltime_seconds'])
            rows = remaining[:count]; scope = 'deduplicated_inventory'
        reserved = wall * package['resources']['cpus']
        if state['reserved_cpu_seconds'] + reserved > package['resources']['max_cpu_seconds']:
            state.update(status='stopped', stop_reason='CPU_package_budget_exhausted')
            _save(package, state); _coverage(package, state, _inventory(package), assets)
            return {'submitted': False, 'status': 'stopped_budget'}
        index = len(state['waves']); directory = root / ('wave-%03d' % index); directory.mkdir(exist_ok=False)
        script = directory / 'run.sbatch'; script.write_text(_script(package, package_path, index))
        wave = {'index': index, 'scope': scope, 'rows_keys': [r['cache_key'] for r in rows],
                'rows_hash': stable_hash(rows), 'walltime_seconds': wall, 'cpus': package['resources']['cpus'],
                'memory_mib': package['resources']['memory_mib'], 'reserved_cpu_seconds': reserved,
                'status': 'submission_intent', 'dependency': dependency, 'job_id': None}
        state['reserved_cpu_seconds'] += reserved; state['waves'].append(wave)
        state['status'] = 'submission_intent'; _save(package, state)
        s = package['scheduler']
        args = [s['sbatch'], '--parsable', '--nodes=1', '--ntasks=1', '--no-requeue', '--export=NIL',
                '--signal=B:USR1@60', '--account=' + s['account'], '--partition=' + s['partition'], '--qos=' + s['qos'],
                '--cpus-per-task=' + str(wave['cpus']), '--mem=' + str(wave['memory_mib']) + 'M',
                '--time=' + str(wall // 60), '--chdir=' + package['repository'],
                '--job-name=wp-sem-certainty-' + str(index),
                '--output=' + str(directory / '%j.out'), '--error=' + str(directory / '%j.err')]
        if dependency:
            if not re.fullmatch(r'[0-9]+', str(dependency)): raise ValueError('Invalid prior job dependency')
            args.append('--dependency=afterok:' + str(dependency))
        args.append(str(script))
        try:
            response = command(args, text=True, capture_output=True, timeout=60)
            receipt = {'argv': args, 'returncode': response.returncode, 'stdout': response.stdout, 'stderr': response.stderr}
            atomic_json(directory / 'submission.PRIVATE.json', receipt)
            jid = response.stdout.strip().split(';')[0]
            if response.returncode != 0 or not re.fullmatch(r'[0-9]+', jid):
                raise RuntimeError('Scheduler did not return a verified accepted job ID')
        except BaseException as error:
            wave.update(status='submission_unknown_or_failed', exception_class=type(error).__name__)
            state.update(status='stopped', stop_reason='submission_unknown_or_failed_no_retry')
            _save(package, state); _coverage(package, state, _inventory(package), assets)
            raise
        wave.update(status='submitted', job_id=jid); state['status'] = 'submitted'; _save(package, state)
        return {'submitted': True, 'job_id': jid, 'wave': index, 'scope': scope}


def execute_wave(package_path, index, *, runner=run_encoder_cpu, submitter=submit_next):
    package_path = Path(package_path).resolve(); package = _json(package_path)
    assets, sanity, preflight = validate_package(package)
    if Path(sys.executable).resolve() != Path(package['python_executable']).resolve():
        raise ValueError('Execution interpreter differs from approved environment')
    root = Path(package['root']); inventory = _inventory(package)
    with _locked(root):
        state = _state(package); wave = state['waves'][index]
        if wave['status'] != 'submitted' or wave['job_id'] != os.environ.get('SLURM_JOB_ID'):
            raise ValueError('Wrong allocation or wave already attempted')
        job = slurm_fields(subprocess.check_output([package['scheduler']['scontrol'], 'show', 'job', wave['job_id'], '-o'], text=True))
        resources = {**{k: package['scheduler'][k] for k in ('account', 'partition', 'qos')},
                     'cpus': wave['cpus'], 'memory_mib': wave['memory_mib'], 'gpus': 0,
                     'walltime_seconds': wave['walltime_seconds']}
        allocation_check({'resources': resources}, job, dict(os.environ), [])
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in {'', '-1', 'NoDevFiles'}:
            raise ValueError('CPU-only execution requires explicitly hidden CUDA devices')
        directory = root / ('wave-%03d' % index)
        with (directory / 'attempt.PRIVATE.json').open('x') as handle:
            json.dump({'job_id': wave['job_id'], 'package_scope_hash': package_scope(package), 'allocation': job}, handle)
        wave['status'] = 'running'; state['status'] = 'running'; _save(package, state)
    rows_by_key = {r['cache_key']: r for r in (sanity if wave['scope'] == 'synthetic_sanity' else inventory)}
    rows = [rows_by_key[key] for key in wave['rows_keys']]
    if stable_hash(rows) != wave['rows_hash']: raise ValueError('Planned exact wave inputs changed')
    rows_by_key = {r['cache_key']: r for r in rows}
    remaining_seconds = time_seconds(job['TimeLimit']) - time_seconds(job.get('RunTime', '00:00:00')) - 60
    cache = MeasurementCache(Path(package['cache_path'])); protocol = evaluator_protocol(package, assets)
    completed = {}; journal_path = directory / 'progress.PRIVATE.jsonl'
    old_handlers = {}
    def interrupted(*_): raise TimeoutError('Scheduler early-termination signal; no retry')
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        old_handlers[sig] = signal.signal(sig, interrupted)
    error_class = None; result = None; decision = None
    try:
        if remaining_seconds < 60: raise TimeoutError('Insufficient actual remaining allocation')
        plan = {'version': 'semantic-cpu-plan/1', 'mode': 'certainty', 'scope': wave['scope'],
                'execution_enabled': True, 'device': 'cpu', 'gpus': 0, 'automatic_retry': False,
                'protocol': CERTAINTY_PROTOCOL, 'environment_versions': package['environment_versions'],
                'limits': {'max_requests': len(rows), 'batch_size': 1, 'threads': wave['cpus'],
                           'memory_mib': wave['memory_mib'], 'walltime_seconds': min(3600, remaining_seconds),
                           'max_characters': sum(len(r['text']) for r in rows), 'max_input_tokens': 60 * len(rows)}}
        approval = {'state': 'approved', 'cpu_neural_execution': True, 'plan_hash': stable_hash(plan),
                    'rows_hash': stable_hash(rows), 'assets_hash': stable_hash(assets),
                    'valid_until': package['approval']['valid_until'],
                    'accepted_sanity_result_sha256': state.get('accepted_sanity_result_sha256'),
                    'parent_work_package_scope_hash': package_scope(package)}
        atomic_json(directory / 'derived_plan.PRIVATE.json', {'plan': plan, 'approval': approval})
        with journal_path.open('x') as journal:
            def progress(event):
                journal.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'); journal.flush(); os.fsync(journal.fileno())
                if event['event'] == 'result':
                    value = event['result']; source_key = value['cache_key']
                    if source_key not in rows_by_key or source_key in completed: raise ValueError('Duplicate or foreign incremental output')
                    expected = certainty_result(rows_by_key[source_key], value['value'], full_token_count=value['full_token_count'])
                    if any(value.get(k) != v for k, v in expected.items()): raise ValueError('Incremental certainty output invalid')
                    cache.put(_cache_key(rows_by_key[source_key], protocol),
                              {'result': value, 'evaluator_identity': protocol, 'source_cache_key': source_key})
                    completed[source_key] = value
            result = runner(plan, approval, asset_manifest=assets, rows=rows, progress=progress)
        if set(completed) != set(wave['rows_keys']) or len(result.get('results', [])) != len(rows):
            raise ValueError('Runner did not publish every incremental result')
        if wave['scope'] == 'synthetic_sanity': decision = sanity_decision(sanity, result, preflight)
        for key in ('requests_per_second', 'load_seconds'):
            if not math.isfinite(result[key]) or result[key] < 0: raise ValueError('Invalid measured performance')
        if result['requests_per_second'] <= 0: raise ValueError('Nonpositive measured performance')
    except BaseException as error:
        error_class = type(error).__name__
    finally:
        cache.close()
        for sig, old in old_handlers.items(): signal.signal(sig, old)
    artifact = {'complete': error_class is None, 'failure_class': error_class, 'result': result,
                'incremental_completed': len(completed), 'automatic_retry': False, 'decision': decision,
                'rows_hash': wave['rows_hash'], 'assets_hash': stable_hash(assets)}
    atomic_json(directory / 'result.PRIVATE.json', artifact)
    with _locked(root):
        state = _state(package); wave = state['waves'][index]
        wave['result_sha256'] = file_sha(directory / 'result.PRIVATE.json')
        if error_class:
            wave['status'] = 'failed'; state.update(status='stopped', stop_reason='CPU_execution_failed:' + error_class)
        elif decision is not None and not decision['accepted']:
            wave['status'] = 'sanity_failed'; state.update(status='stopped', stop_reason='certainty_application_sanity_failed')
        else:
            wave['status'] = 'completed'
            state['measured_throughput'] = min(state.get('measured_throughput', result['requests_per_second']), result['requests_per_second'])
            state['measured_load_seconds'] = max(state.get('measured_load_seconds', 0), result['load_seconds'])
            if decision is not None:
                state.update(sanity_accepted=True, status='sanity_passed', accepted_sanity_result_sha256=wave['result_sha256'])
            else: state['status'] = 'inventory_progress'
        _save(package, state); _coverage(package, state, inventory, assets)
    if state['status'] == 'stopped': return {'status': 'stopped', 'reason': state['stop_reason']}
    # afterok prevents overlap while this allocation finishes writing its receipt.
    try:
        return submitter(package_path, dependency=wave['job_id'])
    except BaseException as error:
        with _locked(root):
            state = _state(package)
            state.update(status='stopped', stop_reason='next_wave_not_submitted:' + type(error).__name__)
            _save(package, state); _coverage(package, state, inventory, assets)
        raise


def reconcile(package_path, *, command=subprocess.run):
    """Explicit resume action: account jobs and mark interrupted work unavailable."""
    package = _json(package_path)
    assets, _, _ = validate_package(package, require_approval=False)
    root = Path(package['root'])
    with _locked(root):
        state = _state(package); ids = [w['job_id'] for w in state['waves'] if w.get('job_id')]
        if not ids: return {'status': state['status'], 'submitted_jobs': 0}
        result = command([package['scheduler']['sacct'], '-j', ','.join(ids), '-n',
                          '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS,TotalCPU,MaxRSS,AllocTRES', '--parsable2'],
                         text=True, capture_output=True, timeout=60)
        if result.returncode: raise RuntimeError('CPU accounting unavailable')
        (root / 'CPU_ACCOUNTING.PRIVATE.txt').write_text(result.stdout)
        allocation = {r[0]: r for r in (x.split('|') for x in result.stdout.splitlines()) if r[0] in ids}
        terminal = {'COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE'}
        for wave in state['waves']:
            row = allocation.get(wave.get('job_id'))
            if row:
                wave['scheduler_accounting'] = row
                if 'gres/gpu' in row[7]: raise ValueError('Unexpected GPU accounting')
                if wave['status'] in {'running', 'submitted'} and row[1].split()[0].rstrip('+') in terminal:
                    wave['status'] = 'interrupted_without_complete_receipt'
                    state.update(status='stopped', stop_reason='interrupted_allocation_no_automatic_retry')
                elif row[1].split()[0].rstrip('+') in terminal - {'COMPLETED'}:
                    state.update(status='stopped', stop_reason='failed_allocation_or_unsatisfied_success_dependency')
        state['actual_accounted_CPU_seconds'] = sum(int(r[3]) * int(r[4]) for r in allocation.values())
        state['accounting_complete'] = len(allocation) == len(ids)
        if state['actual_accounted_CPU_seconds'] > package['resources']['max_cpu_seconds']:
            raise ValueError('Actual allocation accounting exceeds approved CPU envelope')
        _save(package, state); _coverage(package, state, _inventory(package), assets)
        return {'status': state['status'], 'submitted_jobs': len(ids), 'accounting_complete': state['accounting_complete']}
