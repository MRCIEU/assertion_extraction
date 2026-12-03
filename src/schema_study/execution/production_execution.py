"""One bounded inference path behind IntegratedBinding and the canonical ledger.

This module imports no neural framework at import time. No reservation, retry,
submission, training, or resource controller is implemented here.
"""
from __future__ import annotations
import json
from pathlib import Path
import time

from schema_study.extraction.efficiency_preparation import token_batch, token_identity
from schema_study.execution.formal_acceptance import ledger_record, completeness, accepted_unit_receipt
from schema_study.design.joint_contract import identity
from schema_study.extraction.prepared_qwen import atomic_output
from schema_study.execution.production_acceptance import MODES, cache_identity, require_mode_acceptance
from schema_study.execution.resource_contract import digest, require
from schema_study.execution.runtime_binding import read_bound


def publish(path, value):
    with atomic_output(Path(path)) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def validate_wave(binding, spec, rows, *, preparation_only=False):
    """Pure checks against the already bound resource workload, including builds."""
    if spec.get('version') == 'wp2a-profile-wave-v1':
        from schema_study.execution.inference_profiling import validate_profile_wave
        return validate_profile_wave(binding,spec,rows)
    require(spec.get('version') == 'production-wave-v1', 'Unknown production contract')
    require(spec.get('executable') is (not preparation_only), 'Production wave execution state differs')
    require(spec.get('purpose') in ('formal', 'efficiency_profile'), 'Unknown execution purpose')
    require(spec['execution_identity'] == binding.proposal['identity'], 'Wave execution identity differs')
    require(binding.plan['mode'] == 'inference', 'Production path requires the inference allocation mode')
    require(spec['cache_identity'] == cache_identity(binding.proposal['identity'], spec['model_epoch']), 'Cache identity differs')
    require([u['planned_unit_id'] for u in spec['units']] == binding.proposal['unit_ids'], 'Ordered allocation units differ')
    if preparation_only:
        require(spec['max_batch_seconds'] is None and spec['stop_margin_seconds'] is None,
                'Unmeasured preparation must not invent timing budgets')
    else:
        require(type(spec['stop_margin_seconds']) is int and spec['stop_margin_seconds'] >= 60, 'Explicit publication/stop margin required')
        require(type(spec['max_batch_seconds']) in (int, float) and spec['max_batch_seconds'] > 0, 'Bounded batch time allowance required')
        require(spec['max_batch_seconds'] + spec['stop_margin_seconds'] < binding.plan['resources']['walltime_seconds'], 'No bounded execution window')
    require(binding.plan['decoding']['temperature'] == 0, 'Only frozen greedy decoding is supported')
    require(all(r['max_new_tokens'] == binding.plan['decoding']['max_new_tokens'] for r in rows), 'Generation cap differs from decoding identity')
    lookup = {r['request_id']: r for r in rows}
    require(len(lookup) == len(rows), 'Duplicate source request')
    resources = {u['unit_id']: u for u in binding.workload['units']}
    used = set(); builds = set(); all_modes = {m: [] for m in MODES}
    total_input = total_output = total_work = 0
    for unit in spec['units']:
        require(unit['mode'] in MODES, 'Unknown execution mode')
        require(len(set(unit['request_ids'])) == len(unit['request_ids']) > 0, 'Empty/duplicate atomic population')
        require(len(unit['request_ids']) == len(unit['resource_item_ids']), 'Resource/request mapping differs')
        require(len({lookup[r]['condition'] for r in unit['request_ids']}) == 1, 'Atomic unit must have one condition')
        resource = resources[unit['planned_unit_id']]
        require(resource['identity'] == spec['execution_identity'] and resource['kind'] == 'inference', 'Resource unit identity differs')
        items = {i['item_id']: i for i in resource['items']}
        expected = list(unit['resource_item_ids'])
        prefix = unit.get('prefix_ids', [])
        if unit['mode'] == 'prefix_b1':
            require(prefix and unit['prefix_group'] == token_identity(prefix), 'Exact prefix group missing')
            build = unit.get('prefix_build_item_id')
            if build is not None:
                require(unit['prefix_group'] not in builds, 'Duplicate prefix construction')
                b = items[build]
                require(b['input_sha256'] == token_identity(prefix) and b['input_tokens'] == len(prefix)
                        and b['output_tokens_max'] == b['target_tokens'] == 0, 'Unaccounted prefix build')
                expected.insert(0, build); builds.add(unit['prefix_group'])
            require(unit['prefix_group'] in builds, 'Prefix reuse before accounted build')
        else:
            require(not prefix and unit.get('prefix_build_item_id') is None, 'Uncached mode cannot build a cache')
        require(expected == [i['item_id'] for i in resource['items']], 'Resource membership/order differs')
        for rid, item_id in zip(unit['request_ids'], unit['resource_item_ids']):
            row = lookup[rid]; item = items[item_id]; used.add(rid)
            token_batch([row], 151643, binding.plan['limits']['max_sequence_tokens'])
            require(item['input_sha256'] == row['input_sha256'] and item['input_tokens'] == row['input_tokens']
                    and item['output_tokens_max'] == row['max_new_tokens'] and item['target_tokens'] == 0, 'Frozen token budget differs')
            c = item['condition']
            require(c['entity']+'/'+c['predicate'] == row['condition'], 'Frozen condition differs')
            if prefix:
                require(row['input_ids'][:len(prefix)] == prefix and len(row['input_ids']) > len(prefix), 'Prefix not identical')
            if spec['purpose'] == 'efficiency_profile':
                require(c['dataset'] == 'biored' and c['split'] == 'dev' and c['setting'] == 'zero_shot', 'Profiling is fixed development/base only')
            all_modes[unit['mode']].append(rid)
        total_input += resource['input_tokens']; total_output += resource['output_tokens']; total_work += resource['requests']
        if spec['purpose'] == 'formal':
            receipt = read_bound(unit['paired_acceptance']) if unit.get('paired_acceptance') else None
            require_mode_acceptance(unit['mode'], spec['cache_identity'], receipt)
    require(used == set(lookup), 'Extra or missing frozen rows')
    require(total_input == binding.proposal['input_tokens'] and total_output == binding.proposal['output_tokens']
            and total_work == binding.proposal['requests'], 'Wave accounting differs')
    limits = binding.plan['limits']
    require(len(builds) == limits.get('prefix_build_requests',0), 'Execution manifest prefix-build allowance differs')
    require(total_input <= limits['max_total_input_tokens'] and total_output <= limits['max_total_output_tokens']
            and total_work <= limits['max_requests'], 'Execution manifest workload limits exceeded')
    if spec['purpose'] == 'efficiency_profile':
        require(binding.refs['approval'].get('production_purpose') == 'efficiency_profile', 'Profiling optimizations need explicit phase approval')
        require(len(rows) == 48 and len(builds) == 3 and total_work == 147
                and total_input == 1019497 and total_output == 55296, 'Exact Stage 4P profile budget changed')
        require(all(all_modes[m] == all_modes[MODES[0]] for m in MODES), 'Paired profile order differs')
        require({r['condition'] for r in rows} == {'E2/P3', 'E4/P3', 'E5/P3'}, 'Profile conditions changed')
        require(all(sum(r['condition'] == c for r in rows) == 16 for c in ('E2/P3','E4/P3','E5/P3')), 'Profile strata changed')
    return spec


def prepare_wave(binding):
    """Called after asset/allocation checks, before any model load."""
    require(all(getattr(binding, k, False) for k in ('claimed', 'assets_validated', 'allocation_validated')), 'Execution gates incomplete')
    from schema_study.extraction.prepared_qwen import render_tokens
    spec = read_bound(binding.task['production_wave']); frozen_rows = read_bound(binding.task['rows']); rows = []
    for row in frozen_rows:
        require(not {'assistant', 'target'} & set(row), 'Inference/gold separation violated')
        require(row['schema_id'] == binding.schema['schema_id'] and row['population_id'] == binding.task['population_id'], 'Scientific identity differs')
        require(row['condition'] in binding.task['conditions'] and row['prompt_version'] == binding.task['prompt_version'], 'Prompt contract differs')
        require(row['prompt_sha256'] == identity(row['messages']), 'Prompt hash differs')
        rendered = render_tokens(binding.tokenizer, row['messages'])
        require(rendered['input_ids'] == row['input_ids']
                and token_identity(rendered['input_ids']) == row['input_sha256']
                and len(rendered['input_ids']) == row['input_tokens'], 'Frozen tokens/rendering differ')
        # Stage 4P freezes messages and exact tokens, without a redundant prompt field.
        # Hydrate only after exact token validation; never rewrite the source artifact.
        prompt = rendered['rendered_prompt']
        require('prompt' not in row or row['prompt'] == prompt, 'Frozen prompt rendering differs')
        rows.append({**row, 'prompt': prompt})
    validate_wave(binding, spec, rows)
    binding.production_wave = spec
    binding.task_validated = True
    return rows


def execution_metadata(binding, row, mode):
    model = binding.refs['model']; tokenizer = binding.refs['tokenizer']['identity']
    adapter = binding.proposal['identity']['adapter']
    from schema_study.execution.bp1_execution import digest as file_digest
    return {'model_id': model['model_id'], 'checkpoint_revision': model['revision'],
            'checkpoint_files_sha256': file_digest(Path(model['checkpoint_manifest'])),
            'adapter_sha256': None if adapter == 'none' else adapter,
            'learning_setting': 'zero_shot' if adapter == 'none' else 'mixed_schema_lora', 'seed': 13,
            'tokenizer_identity': identity(tokenizer), 'chat_template_sha256': tokenizer['chat_template_sha256'],
            'token_ids_sha256': row['input_sha256'], 'decoding_sha256': identity(binding.plan['decoding']),
            'resource_record_id': binding.plan['execution_id'], 'production_mode': mode,
            'resource_identity': binding.proposal['identity']}


def recover_partial(output, spec):
    """Read-only hard-kill recovery; never resume, overwrite, or publish acceptance."""
    output = Path(output); completed = []; unknown = []
    for index, unit in enumerate(spec['units']):
        folder = output / ('unit-%06d' % index)
        for offset, (rid, item) in enumerate(zip(unit['request_ids'], unit['resource_item_ids'])):
            path = folder/('row-%06d.PRIVATE.json' % offset)
            if path.exists():
                row = json.loads(path.read_text())
                require(row['request_id'] == rid and isinstance(row.get('generated_ids'), list), 'Partial artifact identity invalid')
                completed.append(item)
            else:
                unknown.append(item)
        if unit.get('prefix_build_item_id'):
            path = folder/'prefix_build.PRIVATE.json'
            (completed if path.exists() else unknown).append(unit['prefix_build_item_id'])
    return {'completed_resource_item_ids':completed, 'unfinished_or_unpublished_resource_item_ids':unknown,
            'publication_does_not_prove_no_unrecorded_gpu_work':True, 'automatic_retry':False,
            'allocation_cost':'must settle full actual allocation in canonical ledger'}


def execute_units(spec, rows, *, output, generate, build_prefix, metadata, labels, remaining_seconds, observe):
    """Durable unit lifecycle; callbacks are provided ONLY by the gated entry below.

    The pure driver is also exercised with synthetic callbacks without models.
    Completed batches publish immediately. A failed batch has exact unfinished
    identities and is never retried. A hard kill leaves immutable row artifacts.
    """
    output = Path(output); lookup = {r['request_id']: r for r in rows}
    caches = {}; completed_items = []; completed_units = []; stop_reason = 'complete'
    try:
        for index, unit in enumerate(spec['units']):
            folder = output / ('unit-%06d' % index); folder.mkdir(exist_ok=False)
            publish(folder/'membership.PRIVATE.json', unit)
            records = []; expected_execution = {}; prefix = None
            if unit['mode'] == 'prefix_b1':
                key = unit['prefix_group']
                if key not in caches:
                    if remaining_seconds() <= spec['stop_margin_seconds'] + spec['max_batch_seconds']:
                        stop_reason = 'allocation_boundary'; break
                    caches[key] = build_prefix(unit['prefix_ids'])
                    completed_items.append(unit['prefix_build_item_id'])
                    publish(folder/'prefix_build.PRIVATE.json', {'item_id':unit['prefix_build_item_id'], 'observation':observe()})
                prefix = caches[key]
            batch_size = 2 if unit['mode'] == 'uncached_b2' else 1
            for start in range(0, len(unit['request_ids']), batch_size):
                if remaining_seconds() <= spec['stop_margin_seconds'] + spec['max_batch_seconds']:
                    stop_reason = 'allocation_boundary'; break
                requests = [lookup[r] for r in unit['request_ids'][start:start+batch_size]]
                # No partial correspondence is accepted from a malformed backend batch.
                results = generate(unit['mode'], requests, prefix)
                require([r['request_id'] for r in results] == [r['request_id'] for r in requests], 'Backend correspondence changed')
                batch_records = []
                for row, result in zip(requests, results):
                    require(isinstance(result.get('generated_ids'), list) and result.get('eos_token_ids'), 'Actual token/EOS evidence absent')
                    require(result['completion_tokens'] == len(result['generated_ids']) <= row['max_new_tokens']
                            and result['prompt_tokens'] == row['input_tokens'], 'Generation/input count differs')
                    require(all(type(x) is int and x >= 0 for x in result['generated_ids']), 'Invalid generated token identity')
                    require((result['finish_reason'] == 'eos') == bool(result['generated_ids'] and result['generated_ids'][-1] in result['eos_token_ids']), 'EOS/finish evidence differs')
                    el, pl = labels(row['condition']); execution = metadata(row, unit['mode'])
                    reference = {k: row[k] for k in ('request_id','candidate_id','condition','schema_id','population_id','prompt_sha256','prompt_version')}
                    record = ledger_record(row, reference, result, execution, el, pl)
                    record['observation'] = observe()
                    batch_records.append(record); expected_execution[row['request_id']] = execution
                for offset, record in enumerate(batch_records):
                    publish(folder/('row-%06d.PRIVATE.json' % (start+offset)), record)
                    records.append(record); completed_items.append(unit['resource_item_ids'][start+offset])
            if len(records) != len(unit['request_ids']): break
            # Units are one condition, preserving the existing strict parser contract.
            el, pl = labels(lookup[unit['request_ids'][0]]['condition'])
            refs = [{k: lookup[r][k] for k in ('request_id','candidate_id','condition','schema_id','population_id','prompt_sha256','prompt_version')} for r in unit['request_ids']]
            report, _ = completeness(refs, records, entity_labels=el, predicate_labels=pl, expected_execution=expected_execution)
            ledger = folder/'predictions.PRIVATE.jsonl'
            with atomic_output(ledger) as stream:
                for record in records: stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
            receipt_unit = {**unit, 'requests':len(refs), 'token_sequence_identity':digest([[r,lookup[r]['input_sha256']] for r in unit['request_ids']])}
            receipt = accepted_unit_receipt(receipt_unit, ledger, report, {**spec['execution_identity'], 'production_mode':unit['mode']})
            publish(folder/'acceptance.PRIVATE.json', receipt)
            completed_units.append(unit['planned_unit_id'])
    except BaseException:
        stop_reason = 'interrupted_or_failed_no_retry'
        raise
    finally:
        all_items = [i for u in spec['units'] for i in ([u['prefix_build_item_id']] if u.get('prefix_build_item_id') else []) + u['resource_item_ids']]
        publish(output/'progress.PRIVATE.json', {'version':'production-progress-v1', 'stop_reason':stop_reason,
                'completed_resource_item_ids':completed_items, 'unfinished_resource_item_ids':[i for i in all_items if i not in set(completed_items)],
                'accepted_unit_ids':completed_units, 'automatic_retry':False, 'resource_settlement':'canonical_ledger_sacct_required'})


def execute_wave(binding, rows, output, *, allocation_deadline):
    """Single production entry, called by bp1_runtime inside an existing claim."""
    if getattr(binding,'production_wave',{}).get('version') == 'wp2a-profile-wave-v1':
        from schema_study.execution.inference_profiling import execute_profile_wave
        return execute_profile_wave(binding,rows,output,allocation_deadline=allocation_deadline)
    require(all(getattr(binding,k,False) for k in ('claimed','assets_validated','allocation_validated','task_validated')), 'Mandatory execution gates incomplete')
    require(not binding.loaded, 'Model already loaded')
    require(Path(output).resolve() == Path(binding.proposal['output_destination']).resolve(), 'Output differs from the approved resource destination')
    spec = validate_wave(binding, binding.production_wave, rows)
    from schema_study.execution.bp1_execution import manifest_check
    from schema_study.execution.resource_contract import validate_approval
    manifest_check(binding.plan, execute=True); validate_approval(binding.refs['approval'])
    require(allocation_deadline-time.monotonic() > spec['stop_margin_seconds'], 'Allocation deadline passed')
    from schema_study.extraction.efficiency_preparation import ProfileTimings, memory_observation
    from schema_study.extraction.production_inference import transformers_generate, transformers_generate_tokens, prepare_prefix_snapshot
    import torch
    timings = ProfileTimings(lambda: torch.cuda.synchronize())
    with timings.phase('model_and_adapter_load'):
        model, tokenizer = binding.load_assets(training=False, formal_adapter=spec.get('formal_adapter'))
        model.eval()
    eos = tokenizer.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    def generate(mode, batch, prefix):
        with timings.phase('generation_'+mode):
            if mode == 'uncached_b1':
                require(len(batch) == 1, 'Reference must be batch one')
                result = transformers_generate(model, tokenizer, [batch[0]['prompt']], batch[0]['max_new_tokens'], 0, 1)
                result[0]['request_id'] = batch[0]['request_id']
            else:
                result = transformers_generate_tokens(model, tokenizer, batch,
                    max_sequence_tokens=binding.plan['limits']['max_sequence_tokens'], prefix=prefix, cache_identity=spec['cache_identity'], timings=timings)
        return [{**r, 'eos_token_ids':eos} for r in result]
    def build(ids):
        with timings.phase('prefix_build'):
            return prepare_prefix_snapshot(model, ids, spec['cache_identity'])
    def labels(condition):
        e,p = condition.split('/')
        return ([c['label'] for x in binding.schema['levels'] if x['level_id']==e for c in x['categories']],
                [c['label'] for x in binding.schema['predicate_levels'] if x['level_id']==p for c in x['categories']])
    try:
        execute_units(spec, rows, output=output, generate=generate, build_prefix=build,
            metadata=lambda row,mode:execution_metadata(binding,row,mode), labels=labels,
            remaining_seconds=lambda:allocation_deadline-time.monotonic(),
            observe=lambda:{'timing':json.loads(json.dumps(timings.samples)), 'memory':memory_observation(torch,model.device)})
    finally:
        publish(Path(output)/'timing.PRIVATE.json', timings.samples)
