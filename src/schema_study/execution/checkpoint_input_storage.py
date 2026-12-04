"""Lossless CPU storage of decoder checkpoint inputs, not model offloading.

Wrap the existing non-reentrant checkpoint entry, outside its internal hooks.
Only the positional contiguous FP32 hidden state is copied. Original GPU
operators, RNG preservation, checkpoint boundaries and precision are retained.
"""
import functools
import json
import weakref
from pathlib import Path
from schema_study.execution.resource_contract import require

POLICY = 'e5-checkpoint-input-cpu-v1'


class InputStorage:
    def __init__(self, observer=None, maximum_bytes=12 * 2**30):
        self.observer = observer or (lambda record: None)
        self.maximum_bytes = maximum_bytes
        self.live_bytes = self.peak_bytes = self.packed_bytes = 0
        self.packed_count = self.restored_count = 0

    def _release(self, size):
        self.live_bytes -= size

    def snapshot(self):
        return {'policy': POLICY, 'live_cpu_bytes': self.live_bytes,
                'peak_cpu_bytes': self.peak_bytes, 'packed_bytes': self.packed_bytes,
                'packed_count': self.packed_count, 'restored_count': self.restored_count,
                'lossless': True, 'synchronous_copy': True}

    def checkpoint(self, original, function, hidden, *, layer, **kwargs):
        import torch
        require(hidden.dtype == torch.float32 and hidden.is_contiguous(),
                'Checkpoint input dtype/layout changed')
        expected = (hidden.device, tuple(hidden.shape), tuple(hidden.stride()), hidden.dtype)

        def pack(tensor):
            # Non-reentrant checkpoint also saves one empty CPU dummy tensor.
            if tensor.numel() == 0:
                return (None, tensor.detach())
            metadata = (tensor.device, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
            require(metadata == expected, 'Unexpected tensor at checkpoint input boundary')
            size = tensor.numel() * tensor.element_size()
            require(self.live_bytes + size <= self.maximum_bytes, 'CPU activation storage bound exceeded')
            cpu = tensor.detach().to(device='cpu', copy=True, non_blocking=False)
            require(cpu.dtype == tensor.dtype and tuple(cpu.stride()) == expected[2],
                    'Lossless checkpoint storage layout differs')
            self.live_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.live_bytes)
            self.packed_bytes += size
            self.packed_count += 1
            weakref.finalize(cpu, self._release, size)
            self.observer(dict(self.snapshot(), event='pack', layer=layer,
                               shape=list(tensor.shape), dtype=str(tensor.dtype)))
            return (metadata, cpu)

        def unpack(saved):
            metadata, cpu = saved
            if metadata is None:
                return cpu
            device, shape, stride, dtype = metadata
            value = cpu.to(device=device, non_blocking=False)
            require(tuple(value.shape) == shape and tuple(value.stride()) == stride
                    and value.dtype == dtype, 'Restored checkpoint input differs')
            self.restored_count += 1
            self.observer(dict(self.snapshot(), event='unpack', layer=layer,
                               shape=list(shape), dtype=str(dtype)))
            return value

        # The inner checkpoint hook overrides these hooks for intermediates.
        # Its input saver is invoked first and therefore uses this outer pair.
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            return original(function, hidden, **kwargs)


def install(model, output_directory):
    """Install only on the frozen 36-layer Qwen decoder; no extra forward."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
    layers = [m for m in model.modules() if isinstance(m, Qwen3DecoderLayer)]
    require(len(layers) == 36, 'Frozen decoder layer count differs')
    path = Path(output_directory) / 'checkpoint_input_storage.PRIVATE.jsonl'

    def observe(record):
        import torch
        record.update(gpu_allocated_bytes=torch.cuda.memory_allocated(),
                      gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        with path.open('a') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')

    store = InputStorage(observe)
    for index, layer in enumerate(layers):
        original = layer._gradient_checkpointing_func
        require(layer.gradient_checkpointing and isinstance(original, functools.partial)
                and original.keywords.get('use_reentrant') is False
                and original.keywords.get('preserve_rng_state', True) is True,
                'Original non-reentrant RNG-preserving checkpoint required')

        def wrapped(function, *args, _original=original, _index=index, **kwargs):
            require(len(args) == 1 and args[0].is_cuda and args[0].ndim == 3
                    and args[0].shape[0] == 1 and args[0].shape[2] == 4096,
                    'Only one complete CUDA hidden-state input may be offloaded')
            return store.checkpoint(_original, function, args[0], layer=_index, **kwargs)

        layer._gradient_checkpointing_func = wrapped
    return store
