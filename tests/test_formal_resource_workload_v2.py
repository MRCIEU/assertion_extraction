"""Synthetic exact C head/selection accounting; no scheduler or real ledger access."""
import copy
import tempfile
import unittest
from pathlib import Path

from schema_study.execution.resource_contract import ResourceError, digest, bind_workload, validate_proposal
from schema_study.execution.resource_workload import (combine_manifests, compile_formal_units,
                                           summarize_workload, estimate_wave)
from test_resource_accounting import fixture, proposal, scenario, snapshot, NOW, CREATED


class FormalClassificationWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='synthetic-classification-workload-')
        self.root = Path(self.tmp.name)
        self.approval, self.profile, self.old, self.task, self.tokens = fixture(self.root)
        identity = self.old['units'][4]['identity']
        train = {'dataset': 'biored', 'split': 'train', 'entity': 'E2', 'predicate': 'P1', 'setting': 'sft_train'}
        dev = {**train, 'split': 'dev', 'setting': 'sft_eval'}
        self.descriptors = [{'unit_id': 'C.E2.P1.epoch1', 'kind': 'training', 'identity': identity,
            'formal_group': 'C', 'task_version': 'formal-three-groups/2.0.0', 'target_kind': 'classification_heads',
            'training_steps': 1, 'checkpoint_boundary': True,
            'items': [{'item_id': 'train.1', 'condition': train, 'role': 'training', 'classification_targets': 4},
                      {'item_id': 'train.2', 'condition': train, 'role': 'training', 'classification_targets': 4},
                      {'item_id': 'dev.1', 'condition': dev, 'role': 'development_selection'}]}]
        self.measured = [self.measure('train.1', 600, 512, 4), self.measure('train.2', 200, 200, 4), self.measure('dev.1', 300, 300, 0)]

    def tearDown(self): self.tmp.cleanup()

    @staticmethod
    def measure(item_id, tokens, window, targets):
        return {'item_id': item_id, 'input_tokens': tokens, 'target_tokens': 0,
                'schema_prefix_tokens': 20, 'output_tokens_max': 0, 'output_tokens_expected': 0,
                'input_sha256': digest(item_id), 'schema_prefix_sha256': 'c'*64,
                'max_window_tokens': window, 'classification_targets': targets}

    def compile(self, descriptors=None, measured=None):
        return compile_formal_units(descriptors or self.descriptors, measured or self.measured)

    def test_compile_counts_and_canonical_bind_preserve_all_roles(self):
        compiled = self.compile(); workload = compiled['workload']; unit = workload['units'][0]
        self.assertEqual(unit['training_examples'], 2); self.assertEqual(unit['requests'], 1)
        self.assertEqual(unit['training_steps'], 1); self.assertEqual(unit['input_tokens'], 1100)
        self.assertEqual(unit['target_tokens'], 0); self.assertEqual(unit['output_tokens'], 0)
        self.assertEqual(unit['classification_targets'], 8)
        self.assertEqual(unit['training_input_tokens'], 800)
        self.assertEqual(unit['development_selection_requests'], 1)
        self.assertEqual(unit['development_selection_input_tokens'], 300)
        self.assertEqual(unit['max_input_tokens_per_request'], 600)
        self.assertEqual(unit['max_sequence_tokens'], 512)
        self.assertEqual(unit['target_kind'], 'classification_heads')
        self.assertEqual(unit['task_version'], 'formal-three-groups/2.0.0')
        self.assertEqual(unit['items'][-1]['condition']['setting'], 'sft_eval')
        self.assertEqual(unit['items'][-1]['role'], 'development_selection')
        approval = {**self.approval, 'matrix_sha256': digest(workload), 'conditions': workload['conditions']}
        proposed = proposal(approval, workload)
        bind_workload(approval, proposed, workload)
        self.assertEqual(validate_proposal(approval, proposed, now=NOW), 600)
        changed = copy.deepcopy(proposed); changed['requests'] = 0
        with self.assertRaisesRegex(ResourceError, 'requests'): bind_workload(approval, changed, workload)

    def test_summary_does_not_call_development_training(self):
        summary = summarize_workload(self.compile()['workload'])
        self.assertEqual((summary['training_examples'], summary['requests'], summary['sft_evaluation_requests']), (2, 1, 1))
        dev = summary['by_condition']['biored|dev|sft_eval|E2|P1']
        self.assertEqual(dev['training_examples'], 0); self.assertEqual(dev['requests'], 1)

    def test_existing_canonical_ledger_engine_reserves_both_c_roles_without_new_budget(self):
        from schema_study.execution.resource_ledger import ResourceLedger
        workload = self.compile()['workload']
        approval = {**self.approval, 'matrix_sha256': digest(workload), 'conditions': workload['conditions']}
        # This is an isolated temporary synthetic ledger, never the BP1 ledger.
        ledger = ResourceLedger(approval['ledger_path'], approval, self.profile, workload)
        ledger.initialize(now=CREATED)
        ledger.reserve(proposal(approval, workload), snapshot(), now=NOW)
        result = ledger.summary()
        self.assertEqual(result['project_gpu_ceiling_seconds'], approval['total_gpu_seconds'])
        self.assertEqual(result['outstanding_gpu_seconds'], 600)
        self.assertEqual(result['workload_consumed_or_reserved']['training_examples'], 2)
        self.assertEqual(result['workload_consumed_or_reserved']['requests'], 1)
        self.assertEqual(result['workload_consumed_or_reserved']['target_tokens'], 0)

    def test_actual_optimizer_work_unaffected_by_more_selection_requests(self):
        descriptors = copy.deepcopy(self.descriptors); measured = copy.deepcopy(self.measured)
        descriptors[0]['items'].append({'item_id': 'dev.2', 'condition': descriptors[0]['items'][-1]['condition'], 'role': 'development_selection'})
        measured.append(self.measure('dev.2', 100, 100, 0))
        unit = self.compile(descriptors, measured)['workload']['units'][0]
        self.assertEqual((unit['training_steps'], unit['training_examples'], unit['requests']), (1, 2, 2))

    def test_selection_cost_uses_forward_rate_and_missing_rate_blocks(self):
        units = self.compile()['workload']['units']
        rates = scenario(training_tokens_per_second=10, encoder_forward_tokens_per_second=100)
        estimated = estimate_wave(units, rates)
        self.assertEqual(estimated['estimated_seconds'], 10 + 800/10 + 300/100)
        rates.pop('encoder_forward_tokens_per_second')
        with self.assertRaisesRegex(ResourceError, 'forward throughput'): estimate_wave(units, rates)

    def test_measured_encoder_cost_must_cover_total_window_work_not_only_512_tokens(self):
        units = self.compile()['workload']['units']
        rates = scenario(evidence_kind='measured', training_tokens_per_second=10,
                         encoder_forward_tokens_per_second=100, measured_max_sequence_tokens=512,
                         measured_identity_sha256=[digest(units[0]['identity'])])
        with self.assertRaises(ResourceError): estimate_wave(units, rates)
        rates['measured_max_processed_tokens_per_request'] = 599
        with self.assertRaisesRegex(ResourceError, 'full-document'): estimate_wave(units, rates)
        rates['measured_max_processed_tokens_per_request'] = 600
        self.assertEqual(estimate_wave(units, rates)['estimated_seconds'], 93)

    def test_cross_dataset_or_wrong_selection_setting_rejected(self):
        for index, field, value in [(0, 'dataset', 'bc8'), (0, 'split', 'dev'),
                                    (2, 'dataset', 'bc8'), (2, 'split', 'test'),
                                    (2, 'setting', 'sft_train'), (2, 'entity', 'E1')]:
            descriptors = copy.deepcopy(self.descriptors)
            descriptors[0]['items'][index]['condition'][field] = value
            with self.subTest(index=index, field=field), self.assertRaises(ResourceError): self.compile(descriptors)

    def test_partial_classification_flags_and_role_misuse_rejected(self):
        for field, value in [('formal_group', 'B'), ('task_version', 'historical'), ('target_kind', 'assistant_tokens')]:
            descriptors = copy.deepcopy(self.descriptors); descriptors[0][field] = value
            with self.subTest(field=field), self.assertRaises(ResourceError): self.compile(descriptors)
        descriptors = copy.deepcopy(self.descriptors); descriptors[0]['items'][0]['role'] = 'inference'
        with self.assertRaises(ResourceError): self.compile(descriptors)
        descriptors = copy.deepcopy(self.descriptors); descriptors[0]['kind'] = 'inference'; descriptors[0]['training_steps'] = 0
        with self.assertRaises(ResourceError): self.compile(descriptors)

    def test_non_language_targets_and_real_window_bounds_required(self):
        for index, field, value in [(0, 'classification_targets', 1), (0, 'target_tokens', 1),
                                    (0, 'output_tokens_max', 1), (2, 'classification_targets', 2),
                                    (0, 'max_window_tokens', 0), (0, 'max_window_tokens', 601)]:
            measured = copy.deepcopy(self.measured); measured[index][field] = value
            with self.subTest(index=index, field=field), self.assertRaises(ResourceError): self.compile(measured=measured)

    def test_no_development_only_chunk_masquerades_as_training(self):
        descriptors = copy.deepcopy(self.descriptors); descriptors[0]['items'] = descriptors[0]['items'][2:]
        with self.assertRaises(ResourceError): self.compile(descriptors, self.measured[2:])

    def test_ordinary_qwen_still_requires_assistant_targets_and_no_dev_role(self):
        self.assertEqual(combine_manifests(self.task, self.tokens), self.old)
        measurements = copy.deepcopy(self.tokens); measurements['items'][4]['target_tokens'] = 0
        with self.assertRaisesRegex(ResourceError, 'token roles'): combine_manifests(self.task, measurements)
        task = copy.deepcopy(self.task); task['units'][4]['items'][0]['role'] = 'development_selection'
        measurements = copy.deepcopy(self.tokens); measurements['task_sha256'] = digest(task)
        with self.assertRaisesRegex(ResourceError, 'explicit formal C'): combine_manifests(task, measurements)

    def test_c_inference_uses_zero_language_targets_and_preserves_classification_metadata(self):
        descriptors = copy.deepcopy(self.descriptors)
        unit = descriptors[0]; unit['kind'] = 'inference'; unit['training_steps'] = 0
        unit['items'] = [{'item_id': 'test.1', 'role': 'inference', 'condition': {
            'dataset': 'bc8', 'split': 'bc8', 'entity': 'E2', 'predicate': 'P1', 'setting': 'sft_eval'}}]
        result = self.compile(descriptors, [self.measure('test.1', 700, 512, 0)])['workload']['units'][0]
        self.assertEqual((result['training_examples'], result['requests'], result['target_tokens']), (0, 1, 0))
        self.assertEqual(result['target_kind'], 'classification_heads')


if __name__ == '__main__': unittest.main()
