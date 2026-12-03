"""Model-free lifecycle regressions: plain tensor fixture, no nn.Module or weights.

The real binding loader, backend, attach_lora and fit call chain runs; only
external model loading, PEFT injection and CUDA placement use synthetic doubles.
"""
from contextlib import ExitStack, contextmanager
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sys
from types import ModuleType
from importlib.machinery import ModuleSpec


@pytest.fixture(autouse=True)
def tensor_dependencies():
    # Keep collection model-free for the disabled-runtime import boundary test.
    global torch, training
    import torch
    from schema_study import production_lora as training

from schema_study.execution.bp1_smoke import execute_backend
from schema_study.execution.runtime_binding import IntegratedBinding


class TensorFixture:
    def __init__(self):
        self.values = {'base.weight': torch.tensor([1.0, 2.0], requires_grad=True)}
        self.config = SimpleNamespace(hidden_size=1, num_attention_heads=1,
            num_key_value_heads=1, head_dim=1, intermediate_size=1,
            num_hidden_layers=1, _attn_implementation='sdpa', use_cache=True)
        self.is_gradient_checkpointing = False
        self.calls = []
        self.injections = []

    def named_parameters(self): return list(self.values.items())
    def parameters(self): return list(self.values.values())
    def to(self, device): return self
    def train(self): return self
    def gradient_checkpointing_enable(self): self.is_gradient_checkpointing = True
    def enable_input_require_grads(self): pass
    def state_dict(self): return {n: p.detach().clone() for n, p in self.values.items()}
    def load_state_dict(self, state):
        with torch.no_grad():
            for n, p in self.values.items(): p.copy_(state[n])
    def __call__(self, **kwargs):
        # Differentiable arithmetic, not a neural forward pass.
        self.calls.append(kwargs['input_ids'].tolist())
        positions = kwargs['logits_to_keep']
        scalar = sum(p.sum() for n, p in self.values.items() if 'lora_' in n)
        logits = scalar * torch.tensor([0., 1., 2., 3.])
        return SimpleNamespace(logits=logits.expand(1, len(positions), 4))


def synthetic_inject(config, model):
    assert not model.injections
    model.injections.append(config)
    model.peft_config = {'default': config}
    for name in training.LORA_TARGET_MODULES:
        model.values[f'layer.{name}.lora_A.default.weight'] = torch.zeros(32, requires_grad=True)


@contextmanager
def tensor_runtime():
    with ExitStack() as stack:
        peft = ModuleType('peft')
        peft.__spec__ = ModuleSpec('peft', loader=None)
        peft.LoraConfig = lambda **kw: SimpleNamespace(**kw)
        peft.inject_adapter_in_model = synthetic_inject
        # Restore only this entry; do not unload lazily imported Torch modules.
        patches = stack.enter_context(pytest.MonkeyPatch.context())
        patches.setitem(sys.modules, 'peft', peft)
        stack.enter_context(patch.object(training, '_apply_device_policy',
            side_effect=lambda m, c: (torch.device('cpu'), {'model': m, 'synthetic': True})))
        for name in ('manual_seed_all', 'reset_peak_memory_stats', 'synchronize'):
            stack.enter_context(patch.object(torch.cuda, name))
        for name in ('max_memory_allocated', 'max_memory_reserved'):
            stack.enter_context(patch.object(torch.cuda, name, return_value=0))
        stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=False))
        stack.enter_context(patch('schema_study.execution.smoke_observation.gpu_process_memory', return_value={'available': False}))
        yield


def binding(model, plan):
    result = IntegratedBinding.__new__(IntegratedBinding)
    result.claimed = result.assets_validated = result.allocation_validated = result.task_validated = True
    result.loaded = False
    result.plan = plan
    result.proposal = {'identity': {'adapter': 'none'}}
    result.refs = {'approval': {}, 'model': {}}
    result.tokenizer = object()
    return result


def test_actual_fresh_smoke_chain_attaches_once_and_preserves_presentations(tmp_path):
    model = TensorFixture()
    rows = [{'request_id': f'synthetic-{i}', 'input_ids': [i % 2, 1, 2, 3],
             'prompt_tokens': 2, 'eos_id': 3, 'pad_id': 0} for i in range(16)]
    plan = {'mode': 'lora_smoke', 'resources': {'gpus': 1}, 'execution_id': 'synthetic-only',
            'manifests': {'task': {'sha256': 'synthetic-only'}},
            'limits': {'micro_batch_size': 1, 'max_steps': 2, 'max_examples': 32,
                       'max_sequence_tokens': 4, 'max_total_input_tokens': 128}}
    with tensor_runtime(), \
         patch('schema_study.extraction.prepared_qwen.load_verified_model', return_value={'model': model}), \
         patch('schema_study.execution.runtime_binding.validate_approval'), \
         patch('schema_study.execution.runtime_binding.manifest_check'), \
         patch.object(training, 'attach_lora', wraps=training.attach_lora) as attach:
        metrics = execute_backend(plan, rows, binding(model, plan), tmp_path)
    assert attach.call_count == len(model.injections) == 1
    config = model.injections[0]
    assert (config.r, config.lora_alpha, config.lora_dropout) == (16, 32, .05)
    assert set(config.target_modules) == set(training.LORA_TARGET_MODULES)
    assert model.calls == [[r['input_ids']] for r in rows] * 2
    assert metrics['training_presentations'] == metrics['microbatch_measurements'] == 32
    assert metrics['supervised_target_tokens'] == 64
    assert metrics['training_audit']['lora_attachments'] == 1
    assert metrics['training_audit']['trainable_parameters'] == 224
    assert all(x['dtype'] == 'torch.float32' for x in metrics['training_audit']['trainable_parameter_details'])
    assert metrics['selected_logits_verified'] and not metrics['dense_logits_fallback']
    assert metrics['learning_rates'] == [1e-4, 0.0]
    first, second = metrics['optimizer_updates']
    assert first['learning_rates'] == [1e-4] and first['nonzero_parameter_update']
    assert second['learning_rates'] == [0.0] and not second['nonzero_parameter_update']
    assert second['optimizer_step_executed'] and second['changed_parameter_tensors'] == 0
    assert metrics['checkpoint_written_and_state_reloaded'] and not metrics['fresh_process_reload_measured']
    assert len(metrics['checkpoint_measurements']) == 2
    assert json.loads((tmp_path/'checkpoint/SMOKE_ONLY.PRIVATE.json').read_text())['formal_evaluation_prohibited']
    torch.testing.assert_close(model.values['base.weight'], torch.tensor([1., 2.]))
    assert not model.values['base.weight'].requires_grad


@pytest.mark.parametrize('preinjected', [False, True])
def test_resume_restores_without_replacing_adapter(preinjected):
    from schema_study.extraction.assistant_loss import assistant_position_loss
    configuration = training.production_configuration(micro_batch_size=1, effective_batch_size=16)
    batches = [training.collate_rows([{'input_ids': [0, 1, 2, 3], 'prompt_tokens': 2}]) for _ in range(32)]
    with tensor_runtime():
        first = training.fit(TensorFixture(), batches, configuration=configuration,
                             steps=1, total_steps=2, loss_function=assistant_position_loss)
        fresh = TensorFixture()
        if preinjected: training.attach_lora(fresh, configuration)
        with patch.object(training, 'attach_lora', wraps=training.attach_lora) as attach:
            resumed = training.fit(fresh, batches, configuration=configuration, steps=2,
                total_steps=2, resume=first['checkpoint'], fresh=fresh, loss_function=assistant_position_loss)
        assert attach.call_count == (0 if preinjected else 1)
        assert len(fresh.injections) == 1 and resumed['position'] == 32
        # The resumed second step has zero LR; restored adapter weights remain identical.
        for name, value in first['checkpoint']['adapter'].items():
            torch.testing.assert_close(resumed['checkpoint']['adapter'][name], value)
        with pytest.raises(RuntimeError, match='already present'):
            training.fit(fresh, batches, configuration=configuration, steps=1)
        with pytest.raises(RuntimeError, match='configuration changed'):
            training.fit(fresh, batches, configuration={**configuration, 'rank': 8}, steps=2,
                         total_steps=2, resume=first['checkpoint'], fresh=fresh)
        next(p for n, p in fresh.named_parameters() if 'lora_' in n).requires_grad = False
        with pytest.raises(RuntimeError, match='trainable LoRA'):
            training.fit(fresh, batches, configuration=configuration, steps=2,
                         total_steps=2, resume=first['checkpoint'], fresh=fresh)


def test_frozen_qwen3_8b_expected_trainable_count():
    from schema_study.execution.smoke_observation import expected_lora_parameters
    config = SimpleNamespace(hidden_size=4096, num_attention_heads=32,
        num_key_value_heads=8, head_dim=128, intermediate_size=12288, num_hidden_layers=36)
    assert expected_lora_parameters(config) == 43646976
