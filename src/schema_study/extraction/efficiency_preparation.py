"""Model-free bounds and instrumentation for a disabled profiling proposal."""
from __future__ import annotations
import copy
import hashlib
import json
import time
from contextlib import contextmanager


def token_identity(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def token_batch(rows, pad_id, max_sequence_tokens, *, max_batch_size=2):
    if max_batch_size not in (2,4,8) or not 1 <= len(rows) <= max_batch_size or type(pad_id) is not int or pad_id < 0:
        raise ValueError('Batch exceeds the explicit bounded configuration')
    if type(max_sequence_tokens) is not int or max_sequence_tokens < 1:
        raise ValueError('Explicit positive sequence bound required')
    if any(not isinstance(r['request_id'], str) or not r['request_id'] for r in rows):
        raise ValueError('Request identities must be nonempty strings')
    if len({r['request_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate request identity')
    caps = {r['max_new_tokens'] for r in rows}
    if len(caps) != 1 or any(type(n) is not int or not 0 < n <= 384 for n in caps):
        raise ValueError('Batch must have one shared, bounded per-request generation cap')
    for row in rows:
        ids = row['input_ids']
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError('Invalid input token sequence')
        if row['input_sha256'] != token_identity(ids) or len(ids) != row['input_tokens']:
            raise ValueError('Exact input identity/count differs')
        if len(ids) + row['max_new_tokens'] > max_sequence_tokens:
            raise ValueError('Context bound exceeded; truncation is forbidden')
    width = max(len(r['input_ids']) for r in rows)
    masks = [[0] * (width-len(r['input_ids'])) + [1]*len(r['input_ids']) for r in rows]
    return {'request_ids': [r['request_id'] for r in rows], 'width': width,
            'input_ids': [[pad_id]*(width-len(r['input_ids'])) + list(r['input_ids']) for r in rows],
            'attention_mask': masks,
            # Match pinned GenerationMixin: padding positions have value one.
            'position_ids': [[1]*(width-len(r['input_ids'])) + list(range(len(r['input_ids']))) for r in rows],
            'input_lengths': [len(r['input_ids']) for r in rows], 'max_new_tokens': next(iter(caps)),
            'padding_tokens': len(rows)*width-sum(len(r['input_ids']) for r in rows)}


def extract_outputs(outputs, batch, eos_ids, pad_id, decode):
    """Validate whole-batch correspondence before returning any successful row."""
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    if len(outputs) != len(batch['request_ids']) or not eos_ids:
        raise ValueError('Missing/extra output rows or EOS contract')
    results = []
    for i, output in enumerate(outputs):
        if list(output[:batch['width']]) != batch['input_ids'][i]:
            raise ValueError('Generated row no longer corresponds to its request')
        continuation = list(output[batch['width']:])
        if len(continuation) > batch['max_new_tokens']:
            raise ValueError('Generation exceeded per-request cap')
        produced, reason = [], 'incomplete'
        for j, token in enumerate(continuation):
            if token == pad_id and token not in eos_ids:
                break
            produced.append(int(token))
            if token in eos_ids:
                if any(x != pad_id for x in continuation[j+1:]):
                    raise ValueError('Non-padding tokens after EOS')
                reason = 'eos'
                break
        if reason != 'eos' and len(produced) == batch['max_new_tokens']:
            reason = 'length'
        results.append({'request_id': batch['request_ids'][i], 'raw': decode(produced, skip_special_tokens=True),
                        'generated_ids': produced, 'prompt_tokens': batch['input_lengths'][i],
                        'completion_tokens': len(produced), 'finish_reason': reason,
                        'output_complete': reason == 'eos', 'backend': 'transformers'})
    return results


CACHE_FIELDS = ('model', 'adapter', 'tokenizer', 'precision', 'attention', 'rope', 'environment', 'model_epoch')


class PrefixSnapshot:
    """Allocation-local, immutable-in-use prefix cache. No cross-adapter reuse."""
    def __init__(self, prefix_ids, cache, identity, owner):
        if any(not identity.get(k) for k in CACHE_FIELDS) or identity['precision'] != 'bf16':
            raise ValueError('Incomplete cache execution identity')
        if not prefix_ids or cache.get_seq_length() != len(prefix_ids):
            raise ValueError('Cache length differs from exact prefix')
        self._prefix = tuple(prefix_ids)
        self._identity = copy.deepcopy(identity)
        self._owner = owner
        self._cache = copy.deepcopy(cache)

    def fork(self, full_ids, identity, owner):
        if owner is not self._owner or identity != self._identity:
            raise ValueError('Model/adapter/environment cache identity changed')
        if tuple(full_ids[:len(self._prefix)]) != self._prefix or len(full_ids) <= len(self._prefix):
            raise ValueError('Exact prefix mismatch or missing suffix')
        if self._cache.get_seq_length() != len(self._prefix):
            raise ValueError('Stored prefix cache mutated')
        return copy.deepcopy(self._cache)


def kv_bytes(config, tokens, batch_size=1):
    """BF16 full-attention KV tensors only; excludes weights/activations/allocator."""
    if any(type(x) is not int or x < 0 for x in (tokens, batch_size)) or batch_size < 1:
        raise ValueError('Invalid cache dimensions')
    return 2 * config['num_hidden_layers'] * config['num_key_value_heads'] * config['head_dim'] * 2 * tokens * batch_size


class ProfileTimings:
    """Caller supplies device synchronization; unavailable phases stay explicit."""
    def __init__(self, synchronize):
        self.synchronize = synchronize
        self.samples = {}

    @contextmanager
    def phase(self, name):
        self.synchronize()
        start = time.perf_counter()
        success = False
        try:
            yield
            self.synchronize()
            success = True
        finally:
            self.samples.setdefault(name, []).append({'seconds': time.perf_counter()-start, 'completed': success})

    def unavailable(self, name, reason):
        self.samples[name] = {'value': None, 'reason': reason}


def inference_proposal(rows, modes=('uncached_b1', 'uncached_b2', 'prefix_b1')):
    if tuple(modes) != ('uncached_b1', 'uncached_b2', 'prefix_b1'):
        raise ValueError('Only the fixed three-mode comparison is prepared')
    groups = {}
    for row in rows:
        groups.setdefault(row['condition'], []).append(row)
    if set(groups) != {'E2/P3', 'E4/P3', 'E5/P3'} or any(len(v) != 16 for v in groups.values()):
        raise ValueError('Require exactly 16 fixed requests per representative condition')
    if len({r['request_id'] for r in rows}) != 48:
        raise ValueError('Profiling identities are not distinct')
    for row in rows:
        token_batch([row], 151643, 32768)
    return {'version': 'efficiency-profile-v1', 'executable': False, 'approved': False,
            'modes': list(modes), 'distinct_requests': 48, 'max_requests': 48*len(modes),
            'max_input_tokens': sum(r['input_tokens'] for r in rows)*len(modes),
            'max_output_tokens': sum(r['max_new_tokens'] for r in rows)*len(modes),
            'max_steps': 0, 'max_walltime_seconds': None, 'walltime_reason': 'Requires frozen Stage 4S measurements and approval',
            'proposed_gpu_type': 'A100', 'gpus': 1, 'concurrency': 1, 'automatic_retry': False,
            'request_order_by_mode': {m: [r['request_id'] for r in rows] for m in modes},
            'resource_accounting': 'Stage 4D ResourceLedger; no reservation created',
            'cache_acceptance': 'Paired equality against uncached reference required; not established'}


def training_window(task, measurements, effective_batch=16):
    """Shortest original-order prefix of complete steps covering all length strata.

    No filtering, bucketing or jump to a later optimisation state is permitted.
    """
    items = [x for u in task['units'] for x in u['items']]
    measured = {m['item_id']: m for m in measurements['items']}
    if task.get('schedule') != 'stratified_once' or len(items) % effective_batch:
        raise ValueError('Frozen stratified_once complete-step schedule required')
    selected, seen = [], set()
    for start in range(0, len(items), effective_batch):
        step = items[start:start+effective_batch]
        selected.extend(step)
        for item in step:
            e = item['condition']['entity']
            seen.add('short' if e in ('E0','E1','E2') else 'medium' if e in ('E3','E4') else 'long')
        if len(seen) == 3:
            break
    if len(seen) != 3:
        raise ValueError('No complete representative prefix')
    return {'executable': False, 'approved': False, 'item_ids': [i['item_id'] for i in selected],
            'max_examples': len(selected), 'max_steps': len(selected)//effective_batch,
            'max_input_tokens': sum(measured[i['item_id']]['input_tokens'] for i in selected),
            'max_target_tokens': sum(measured[i['item_id']]['target_tokens'] for i in selected),
            'micro_batch_size': 1, 'gradient_accumulation': effective_batch,
            'total_training_horizon': sum(u['training_steps'] for u in task['units']),
            'order': 'Exact prefix of frozen order; original optimiser-step composition',
            'max_walltime_seconds': None, 'walltime_reason': 'Requires Stage 4S step/checkpoint measurements',
            'proposed_gpu_type': 'A100', 'gpus': 1, 'concurrency': 1, 'automatic_retry': False}


class ForwardTimings:
    """Optional forward hooks; synchronisation overhead must be reported.

    First forward includes prefill plus logits. Later one-token forwards are
    decoding model time, not full sampling-loop time. TTFT remains unavailable
    without observing the emitted first token (e.g. a streamer).
    """
    def __init__(self, synchronize):
        self.synchronize = synchronize
        self.calls = []
        self._pending = None
        self._handles = []

    def before(self, module, args, kwargs):
        self.synchronize()
        ids = kwargs.get('input_ids')
        if ids is None:
            raise ValueError('Forward timing needs observable input_ids')
        cache = kwargs.get('past_key_values')
        past = 0 if cache is None else cache.get_seq_length()
        self._pending = (time.perf_counter(), int(ids.shape[-1]), past)

    def after(self, module, args, kwargs, output):
        self.synchronize()
        start, length, past = self._pending
        first = not self.calls
        phase = 'cold_prefill_plus_logits' if first and past == 0 else 'suffix_prefill_plus_logits' if first else 'decode_forward'
        self.calls.append({'phase': phase, 'seconds': time.perf_counter()-start,
                           'query_positions': length, 'past_positions': past})
        self._pending = None

    def attach(self, model):
        if self._handles:
            raise ValueError('Timing hooks already attached')
        self._handles = [model.register_forward_pre_hook(self.before, with_kwargs=True),
                         model.register_forward_hook(self.after, with_kwargs=True)]
        return self

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def report(self):
        return {'forward_calls': self.calls, 'synchronisation_overhead_included': True,
                'time_to_first_token': None, 'time_to_first_token_reason': 'No emitted-token observation',
                'prefill_without_logits': None, 'prefill_without_logits_reason': 'Forward does not separate these operations',
                'failed_inflight_forward': self._pending is not None}


def publish_profile_batch(path, expected_ids, results):
    """One immutable complete batch artifact; not a second resource ledger."""
    from schema_study.extraction.prepared_qwen import atomic_output
    if [r['request_id'] for r in results] != list(expected_ids):
        raise ValueError('Cannot publish a partial or reordered batch')
    with atomic_output(path) as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')


def memory_observation(torch, device, cache=None, process_sample=None):
    """Future allocated-device observation. External sampling must identify PID/time."""
    torch.cuda.synchronize(device)
    result = {'allocated_bytes': torch.cuda.memory_allocated(device),
              'reserved_bytes': torch.cuda.memory_reserved(device),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
              'cache_tensor_bytes': None, 'process_memory_bytes': None, 'gpu_utilisation_percent': None,
              'process_sampling_reason': 'No reliable PID/time-bound NVML sample supplied',
              'cache_reason': 'No cache object supplied',
              'allocation_gpu_seconds': None, 'allocation_reason': 'Stage 4D terminal sacct owns accounting'}
    if cache is not None:
        result['cache_tensor_bytes'] = sum(t.numel()*t.element_size() for layer in cache.layers
                                          for t in (layer.keys,layer.values) if t is not None)
        result['cache_reason'] = 'Stored cache tensors only; other copies and allocator overhead excluded'
    if process_sample is not None:
        if not all(k in process_sample for k in ('pid','timestamp','device_uuid','process_memory_bytes')):
            raise ValueError('Process memory sample lacks identity/time')
        result['process_memory_bytes'] = process_sample['process_memory_bytes']
        result['process_sampling_reason'] = 'External PID/time-bound sample; not PyTorch allocator memory'
        result['process_sample'] = process_sample
        # Device utilisation is not automatically attributable to this process.
    return result
