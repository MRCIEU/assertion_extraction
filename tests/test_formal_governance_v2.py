"""CPU-only synthetic governance checks; no real resource ledger is opened."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

from schema_study.execution.experiment_governance import (
    CANONICAL_LEDGER, VERSION, ConditionJournal, FormalRuntimeGate, atomic_json,
    estimate_cost, formal_runtime_context, measurement_template, read_bound,
    resource_snapshot, retry_disposition, submission_argv, validate_formal_binding,
    file_hash,
    expected_workload,
    execution_inputs,
    verify_checkpoint_receipts,
)
from schema_study.execution.resource_contract import ResourceError, digest
from schema_study.design.joint_contract import identity
from test_resource_accounting import fixture, proposal, NOW


class FormalGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='synthetic-formal-governance-')
        self.root = Path(self.tmp.name)

    def tearDown(self): self.tmp.cleanup()

    def measurement(self, operation='inference', group='A'):
        return {'format': 'formal-measurement-v1', 'group': group, 'operation': operation,
                'status': 'MEASURED', 'synthetic': False, 'execution_identity': {'fixed': 1},
                'evidence_sha256': 'a'*64, 'environment_sha256': 'b'*64,
                'effective_config_sha256': 'c'*64, 'job_id': '999', 'hardware_validated': True,
                'initialisation_seconds': 10, 'peak_memory_mib': 1000,
                'prefill_tokens_per_second': 100, 'decode_tokens_per_second': 20,
                'seconds_per_optimizer_step': 2, 'accounting_unit': 'mig_instance_seconds'}

    def test_state_is_not_resource_ledger_and_matrix_is_bound(self):
        journal = ConditionJournal(self.root/'scientific.json', 'a'*64, ['A-e0p0', 'B-e0p0'])
        data = journal.initialise()
        self.assertEqual(data['canonical_resource_ledger'], CANONICAL_LEDGER)
        self.assertNotIn('budget', data); self.assertNotIn('entries', data)
        self.assertEqual(data, journal.initialise())
        other = ConditionJournal(journal.path, 'b'*64, ['A-e0p0', 'B-e0p0'])
        with self.assertRaises(ResourceError): other.initialise()

    def test_status_transitions_duplicate_and_acceptance(self):
        journal = ConditionJournal(self.root/'journal.json', 'a'*64, ['B'])
        journal.initialise(); ev = {'cpu_checks': 'passed'}
        first = journal.transition('B', 'PREPARED', evidence=ev)
        self.assertEqual(first, journal.transition('B', 'PREPARED', evidence=ev))
        with self.assertRaises(ResourceError): journal.transition('B', 'PREPARED', evidence={'different': True})
        journal.transition('B', 'PENDING_HARDWARE_VALIDATION', evidence={'pending': True})
        with self.assertRaises(ResourceError): journal.transition('B', 'RUNNING', evidence={'bad': True})
        journal.transition('B', 'PENDING_RESOURCE_AUTHORISATION', evidence={'hardware': 'actual receipt'})
        journal.transition('B', 'READY', evidence={'formal_authority': 'bound'})
        with self.assertRaises(ResourceError): journal.transition('B', 'SUBMITTED', evidence={'intent': 1})
        ref = {'ledger_path': CANONICAL_LEDGER, 'execution_id': 'd'*64}
        journal.transition('B', 'SUBMITTED', evidence={'intent': 1}, allocation_reference=ref)
        journal.transition('B', 'RUNNING', evidence={'job': '123'}, allocation_reference=ref)
        journal.transition('B', 'COMPLETED', evidence={'exit_code': 0})
        with self.assertRaises(ResourceError): journal.transition('B', 'VALIDATED', evidence={'complete_population': False})
        result = journal.transition('B', 'VALIDATED', evidence={'complete_population': True, 'identity_verified': True, 'artifact_sha256': 'e'*64})
        self.assertEqual(len(result['conditions']['B']['allocation_references']), 1)
        with self.assertRaises(ResourceError): journal.transition('B', 'PLANNED', evidence={'rerun': True})

    def test_no_measurement_does_not_fabricate_cost(self):
        work = {'group': 'B', 'operation': 'training', 'training_steps': 100}
        result = estimate_cost(work)
        self.assertIsNone(result['estimated_seconds']); self.assertIsNone(result['allocation_seconds'])
        template = measurement_template('B', 'training', {'fixed': 1})
        with self.assertRaises(ResourceError): estimate_cost(work, template, expected_identity={'fixed': 1})

    def test_exact_cost_units_and_no_assumed_mig_conversion(self):
        work = {'group': 'A', 'operation': 'inference', 'input_tokens': 1000,
                'output_tokens_bound': 200, 'publication_margin_seconds': 30}
        result = estimate_cost(work, self.measurement(), expected_identity={'fixed': 1})
        self.assertEqual(result['estimated_seconds'], 30)
        self.assertEqual(result['allocation_seconds'], 60)
        self.assertIsNone(result['physical_gpu_equivalent_seconds'])
        m = self.measurement(); m['physical_gpu_fraction'] = .25
        with self.assertRaises(ResourceError): estimate_cost(work, m, expected_identity={'fixed': 1})
        m['physical_gpu_conversion_evidence_sha256'] = 'e'*64
        self.assertEqual(estimate_cost(work, m, expected_identity={'fixed': 1})['physical_gpu_equivalent_seconds'], 7.5)

    def test_training_cost_counts_separate_initialisations(self):
        work = {'group': 'B', 'operation': 'training', 'training_steps': 100,
                'independent_model_loads': 3, 'publication_margin_seconds': 20}
        result = estimate_cost(work, self.measurement('training', 'B'), expected_identity={'fixed': 1})
        self.assertEqual(result['estimated_seconds'], 230); self.assertEqual(result['allocation_seconds'], 300)

    def test_encoder_cost_uses_all_window_tokens_without_decode(self):
        work = {'group': 'C', 'operation': 'inference', 'processed_input_tokens': 1000, 'publication_margin_seconds': 0}
        m = self.measurement(group='C'); m['encoder_tokens_per_second'] = 50
        m['decode_tokens_per_second'] = None
        result = estimate_cost(work, m, expected_identity={'fixed': 1})
        self.assertEqual(result['estimated_seconds'], 30)
        self.assertFalse(result['worst_case_output_token_bound'])

    def test_foreign_or_synthetic_profile_rejected(self):
        work = {'group': 'A', 'operation': 'inference', 'input_tokens': 1, 'output_tokens_bound': 1, 'publication_margin_seconds': 0}
        for field, value in [('group', 'B'), ('synthetic', True), ('hardware_validated', False), ('execution_identity', {'different': 1}), ('decode_tokens_per_second', 0)]:
            m = self.measurement(); m[field] = value
            with self.subTest(field=field), self.assertRaises(ResourceError): estimate_cost(work, m, expected_identity={'fixed': 1})

    def test_disabled_runtime_never_imports_neural_backend(self):
        path = self.root/'disabled.json'; atomic_json(path, {'formal_contract': VERSION, 'executable': False})
        with self.assertRaises(ResourceError):
            with formal_runtime_context(path): self.fail('must not enter')
        with self.assertRaises(ResourceError): FormalRuntimeGate(None, {}, {}, None, '123')

    def test_profiling_approval_is_not_formal_approval(self):
        with self.assertRaises(ResourceError): validate_formal_binding({'contract': 'bp1-execution/v1', 'executable': True}, {})

    def test_full_formal_binding_rejects_changed_protocol_and_profiling_scope(self):
        a, profile, workload, _, _ = fixture(self.root)
        a.update(ledger_path=CANONICAL_LEDGER, production_purpose='formal', workload_scope='formal_three_groups',
                 phase_authorisation='explicit_new_execution_phase')
        r = {'account': profile['account'], 'partition': profile['partition'], 'qos': 'synthetic', 'gres': 'gpu:a100:1',
             'cpus': 4, 'memory_mib': 32768, 'walltime_seconds': 600, 'gpus': 1, 'nodes': 1, 'tasks': 1}
        profile.update(ledger_path=CANONICAL_LEDGER, resources=r)
        profile['ledger_locking']['directory'] = str(Path(CANONICAL_LEDGER).parent)
        a['scheduler']['profile_sha256'] = digest(profile)
        p = proposal(a, workload)
        protocol = {'synthetic': True, 'formal_groups': ['A', 'B', 'C']}; ph = identity(protocol)
        matrix = [{'condition_id': g+'.E0.P0', 'group': g, 'protocol_sha256': ph} for g in ['A', 'B', 'C']]
        refs = {'approval': a, 'profile': profile, 'workload': workload, 'proposal': p,
                'protocol': {'sha256': ph, 'protocol': protocol}, 'matrix': matrix,
                'dataset': {'protocol_sha256': ph}, 'environment': {'synthetic': True}}
        formal_refs = {key: {'path': '/synthetic/'+key, 'sha256': digest(refs[key])} for key in ['matrix','dataset','environment']}
        binding = {'protocol_sha256': ph, **{k+'_sha256': v['sha256'] for k,v in formal_refs.items()}}
        conditions = [{'condition_id': 'A.E0.P0', 'group': 'A', 'mode': 'evaluate', 'split': 'test',
                       'condition_sha256': 'a'*64, 'config_sha256': 'b'*64}]
        a.update(formal_binding=binding, formal_conditions=conditions)
        plan = {'contract': 'bp1-execution/v1', 'formal_contract': VERSION, 'executable': True, 'synthetic': False,
                'formal_binding': binding, 'formal_refs': formal_refs, 'formal_conditions': conditions,
                'repository_commit': p['identity']['repository_commit'], 'resource_identity': p['identity'],
                'execution_id': p['execution_id'], 'output_dir': p['output_destination'], 'resources': r,
                'mode': 'inference', 'expires_at': a['valid_until']}
        self.assertEqual(validate_formal_binding(plan, refs, now=NOW), plan)
        changed = copy.deepcopy(refs); changed['protocol']['protocol']['extra'] = True
        with self.assertRaisesRegex(ResourceError, 'protocol'): validate_formal_binding(plan, changed, now=NOW)
        changed = copy.deepcopy(refs); changed['approval']['production_purpose'] = 'efficiency_profile'
        with self.assertRaisesRegex(ResourceError, 'Profiling'): validate_formal_binding(plan, changed, now=NOW)
        changed = copy.deepcopy(refs); changed['matrix'][0]['condition_id'] = 'outside'
        with self.assertRaisesRegex(ResourceError, 'absent'): validate_formal_binding(plan, changed, now=NOW)

    def test_bound_jsonl_matrix_keeps_all_rows(self):
        path = self.root/'matrix.jsonl'; path.write_text('{"group":"A"}\n{"group":"B"}\n{"group":"C"}\n')
        rows = read_bound({'path': str(path), 'sha256': file_hash(path), 'encoding': 'jsonl'})
        self.assertEqual([r['group'] for r in rows], ['A','B','C'])

    def test_execution_inputs_preserve_labels_already_in_canonical_matrix(self):
        from schema_study.extraction.joint_extraction import configurations
        cfg = configurations()['A']; cfg['runtime'].update(hardware_validated=True, max_context_tokens=128, max_new_tokens=16)
        condition = {'condition_id': 'A.E0.P0', 'group': 'A', 'entity_level': 'E0', 'predicate_level': 'P0',
                     'entity_labels': ['Entity'], 'predicate_labels': ['Related'], 'model_revision': cfg['scientific']['revision']}
        def bound(name, value):
            path = self.root/name; atomic_json(path, value)
            return {'path': str(path), 'sha256': file_hash(path)}
        data_ref = bound('dataset.json', {'synthetic': True})
        env_hash = 'e'*64
        paths = {'model': str(self.root/'model'), 'tokenizer': str(self.root/'tokenizer'), 'revision': condition['model_revision']}
        asset = bound('synthetic.asset', {'synthetic': True})
        spec = {'condition_id': condition['condition_id'], 'mode': 'evaluate', 'condition_ref': bound('condition.json', condition),
                'config_ref': bound('config.json', cfg), 'condition_sha256': digest(condition), 'config_sha256': digest(cfg),
                'bundle_ref': data_ref, 'data_identity': data_ref['sha256'], 'paths': paths,
                'hardware_ref': bound('hardware.json', {'status': 'VALIDATED', 'synthetic': False, 'group': 'A',
                    'operation': 'evaluate', 'configuration_sha256': digest(cfg), 'environment_sha256': env_hash,
                    'evidence_sha256': 'f'*64, 'job_id': '999'}),
                'asset_receipt_ref': bound('assets.json', {'status': 'VERIFIED', 'revision': paths['revision'],
                    'model_root': paths['model'], 'tokenizer_root': paths['tokenizer'], 'files': [asset]})}
        refs = {'matrix': [condition], 'dataset': {'schema': {'levels': [{'level_id': 'E0', 'categories': [{'label': 'Entity'}]}],
                    'predicate_levels': [{'level_id': 'P0', 'categories': [{'label': 'Related'}]}]},
                    'database': {'path': '/synthetic/data.sqlite'}, 'counts': {'biored/train': 2, 'biored/dev': 1, 'biored/test': 1, 'bc8/bc8': 1}},
                '_manifest_refs': {'dataset': data_ref}, '_formal_binding': {'dataset_sha256': data_ref['sha256'], 'environment_sha256': env_hash}}
        self.assertEqual(execution_inputs(spec, refs), (condition, cfg))
        prepared_manifest = {**condition, 'bundle': data_ref, 'splits': {s: {'examples': n} for s,n in refs['dataset']['counts'].items()},
                             'training_split': None, 'evaluation_splits': ['biored/test','bc8/bc8'], 'gold_input': False,
                             'few_shot_examples': 0, 'materialized_shared_database': '/synthetic/data.sqlite'}
        spec['condition_ref'] = bound('condition.json', prepared_manifest)
        self.assertEqual(execution_inputs(spec, refs), (condition, cfg))
        for changed in [{**prepared_manifest, 'unknown_extra': True},
                        {**prepared_manifest, 'bundle': {**data_ref, 'sha256': 'f'*64}},
                        {**prepared_manifest, 'few_shot_examples': 5}]:
            spec['condition_ref'] = bound('condition.json', changed)
            with self.assertRaises(ResourceError): execution_inputs(spec, refs)
        changed = {**condition, 'entity_labels': ['Other']}
        spec['condition_ref'] = bound('condition.json', changed); spec['condition_sha256'] = digest(changed)
        with self.assertRaisesRegex(ResourceError, 'canonical matrix'): execution_inputs(spec, refs)

    def test_full_workload_counts_rounding_development_and_no_invented_decode(self):
        from schema_study.extraction.joint_extraction import configurations
        counts = {'biored/train': 18725, 'biored/dev': 6007, 'biored/test': 200, 'bc8/bc8': 800}
        matrix = [{'condition_id': g+'.E0.P0', 'group': g, 'granularity': 'E0/P0',
                   'development_artifacts': [] if g == 'A' else ['dev']} for g in ['A','B','C']]
        qtrain = {'condition': 'E0/P0', 'measured': True, 'input': {'count': 18725, 'total': 187250},
                  'output_target': {'count': 18725, 'total': 37450},
                  'sequence': {'count': 18725, 'total': 224700, 'max': 100}}
        evals = [{'condition': 'E0/P0', 'split': s, 'input': {'count': n, 'total': n*10, 'max': 100}}
                 for s,n in counts.items() if s != 'biored/train']
        enc = {s: {'input': {'count': n, 'total': n*8, 'max': 700},
                   'processed_tokens_with_window_overlap': {'count': n, 'total': n*12, 'max': 800}} for s,n in counts.items()}
        stats = {'qwen_training': [qtrain], 'qwen_evaluation': evals, 'encoder': enc}
        result = expected_workload(matrix, {'counts': counts}, stats, configurations())
        b, c = result['conditions'][1]['training'], result['conditions'][2]['training']
        self.assertEqual(b['optimizer_steps'], 1171); self.assertEqual(b['training_examples'], 18725)
        self.assertEqual(b['last_accumulation_examples_per_epoch'], 5)
        self.assertEqual(c['optimizer_steps'], 11710); self.assertEqual(c['training_examples'], 187250)
        self.assertEqual(c['development_selection_forward_examples'], 60070)
        self.assertEqual(c['all_training_allocation_forward_tokens'], (18725+6007)*12*10)
        for group in ['A','B','C']:
            self.assertEqual(result['totals'][group]['formal_evaluation_examples'], 1000)
            self.assertEqual(result['totals'][group]['formal_evaluation_conditions'], 2)
        self.assertIsNone(result['totals']['A']['formal_evaluation_output_tokens_bound'])
        self.assertEqual(result['totals']['C']['formal_evaluation_output_tokens_bound'], 0)
        self.assertEqual(result['totals']['B']['development_reporting_examples'], 6007)
        cfg = configurations(); cfg['A']['runtime']['max_new_tokens'] = 100
        self.assertEqual(expected_workload(matrix, {'counts': counts}, stats, cfg)['totals']['A']['formal_evaluation_output_tokens_bound'], 100000)
        stats['qwen_evaluation'][0]['input']['count'] -= 1
        with self.assertRaises(ResourceError): expected_workload(matrix, {'counts': counts}, stats, cfg)

    def test_encoder_schema_specific_lengths_override_old_source_only_receipt(self):
        from schema_study.extraction.joint_extraction import configurations
        counts = {'biored/train': 17, 'biored/dev': 3, 'biored/test': 2, 'bc8/bc8': 4}
        matrix = [{'condition_id': g+'.'+cell.replace('/', '.'), 'group': g, 'granularity': cell}
                  for g in ['A','B','C'] for cell in ['E0/P0','E1/P0']]
        qt = [{'condition': cell, 'measured': True, 'input': {'count': 17, 'total': 170},
               'output_target': {'count': 17, 'total': 34}, 'sequence': {'count': 17, 'total': 204, 'max': 100}}
              for cell in ['E0/P0','E1/P0']]
        qe = [{'condition': cell, 'split': split, 'input': {'count': n, 'total': n*10, 'max': 100}}
              for cell in ['E0/P0','E1/P0'] for split,n in counts.items() if split != 'biored/train']
        base = {s: {'input': {'count': n, 'total': n*8, 'max': 700},
                    'processed_tokens_with_window_overlap': {'count': n, 'total': n*12, 'max': 800}}
                for s,n in counts.items()}
        second = copy.deepcopy(base)
        for row in second.values():
            row['input']['total'] *= 2; row['processed_tokens_with_window_overlap']['total'] *= 3
        stats = {'qwen_training': qt, 'qwen_evaluation': qe, 'encoder': {'status': 'historical_source_only'},
                 'encoder_by_condition': {'E0/P0': base, 'E1/P0': second}}
        result = expected_workload(matrix, {'counts': counts}, stats, configurations())
        c = result['totals']['C']
        self.assertEqual(c['training_allocation_forward_tokens'], (17+3)*12*10*4)
        self.assertEqual(c['formal_evaluation_processed_input_tokens'], (2+4)*12*4)
        self.assertEqual(c['optimizer_steps'], 40)
        del stats['encoder_by_condition']['E1/P0']
        with self.assertRaisesRegex(ResourceError, 'full matrix'):
            expected_workload(matrix, {'counts': counts}, stats, configurations())

    def test_supervised_checkpoint_requires_independent_manifest_and_selected_completion(self):
        from schema_study.extraction.joint_extraction import configurations, condition_identity, checkpoint_header
        condition = {'condition_id': 'C.E0.P0', 'group': 'C'}; cfg = configurations()['C']; data = 'd'*64
        checkpoint = self.root/'checkpoint'; checkpoint.mkdir()
        expected = condition_identity(condition, cfg, data)
        atomic_json(checkpoint/'header.json', checkpoint_header(expected, 2, 1, 0, 20, 'e'*64))
        (checkpoint/'model.pt').write_bytes(b'synthetic-not-weights')
        (checkpoint/'training_state.pt').write_bytes(b'synthetic-not-state')
        files = {p.name: file_hash(p) for p in checkpoint.iterdir()}
        atomic_json(checkpoint/'files.json', files)
        bound = {'path': str(checkpoint/'files.json'), 'sha256': file_hash(checkpoint/'files.json')}
        completion = self.root/'completion.json'; atomic_json(completion, {'status': 'completed', 'binding': expected, 'selected_checkpoint': str(checkpoint)})
        spec = {'mode': 'evaluate', 'checkpoint': str(checkpoint), 'checkpoint_ref': bound, 'data_identity': data,
                'completion_ref': {'path': str(completion), 'sha256': file_hash(completion)}}
        verify_checkpoint_receipts(spec, condition, cfg)
        with self.assertRaises(ResourceError): verify_checkpoint_receipts({**spec, 'checkpoint_ref': None}, condition, cfg)
        with self.assertRaises(ResourceError): verify_checkpoint_receipts({**spec, 'completion_ref': None}, condition, cfg)
        wrong = self.root/'wrong_completion.json'; atomic_json(wrong, {'status': 'completed', 'binding': expected, 'selected_checkpoint': str(self.root/'different')})
        with self.assertRaisesRegex(ResourceError, 'selection'):
            verify_checkpoint_receipts({**spec, 'completion_ref': {'path': str(wrong), 'sha256': file_hash(wrong)}}, condition, cfg)
        resume = {'mode': 'train', 'resume': str(checkpoint), 'resume_checkpoint_ref': bound, 'data_identity': data}
        verify_checkpoint_receipts(resume, condition, cfg)
        with self.assertRaises(ResourceError): verify_checkpoint_receipts({**resume, 'resume_checkpoint_ref': None}, condition, cfg)
        # Changing both payload header and its self-inventory cannot bypass the approval's old files.json hash.
        atomic_json(checkpoint/'header.json', checkpoint_header(expected, 3, 1, 16, 20, 'e'*64))
        files['header.json'] = file_hash(checkpoint/'header.json'); atomic_json(checkpoint/'files.json', files)
        with self.assertRaisesRegex(ResourceError, 'Bound file changed'): verify_checkpoint_receipts(resume, condition, cfg)

    def test_qlora_checkpoint_receipt_must_pin_adapter_payloads(self):
        from schema_study.extraction.joint_extraction import configurations, condition_identity, checkpoint_header
        condition = {'condition_id': 'B.E0.P0', 'group': 'B'}; cfg = configurations()['B']; data = 'd'*64
        root = self.root/'B'; root.mkdir()
        atomic_json(root/'header.json', checkpoint_header(condition_identity(condition, cfg, data), 1, 0, 16, 2, 'e'*64))
        (root/'training_state.pt').write_bytes(b'synthetic')
        atomic_json(root/'files.json', {p.name: file_hash(p) for p in root.iterdir()})
        spec = {'mode': 'train', 'resume': str(root), 'data_identity': data,
                'resume_checkpoint_ref': {'path': str(root/'files.json'), 'sha256': file_hash(root/'files.json')}}
        with self.assertRaisesRegex(ResourceError, 'required payloads'): verify_checkpoint_receipts(spec, condition, cfg)

    def test_retry_never_automatic_and_attempt_exhaustion(self):
        for failure in ['oom', 'cuda', 'node_fail', 'infrastructure', 'parser']:
            result = retry_disposition(failure, previous_attempts=1, approved_attempts=2)
            self.assertFalse(result['automatic_retry'])
        result = retry_disposition('oom', previous_attempts=2, approved_attempts=2, diagnosis='known')
        self.assertEqual(result['reason'], 'authorised_attempts_exhausted')

    def test_atomic_bound_artifacts_and_canonical_snapshot(self):
        path = self.root/'bound.json'; atomic_json(path, {'synthetic': True})
        ref = {'path': str(path), 'sha256': file_hash(path)}
        self.assertEqual(read_bound(ref), {'synthetic': True})
        atomic_json(path, {'changed': True})
        with self.assertRaises(ResourceError): read_bound(ref)
        ledger = Mock(path=Path(CANONICAL_LEDGER)); ledger.summary.return_value = {
            'completed_gpu_seconds': 117, 'outstanding_gpu_seconds': 100,
            'remaining_gpu_seconds': 3683, 'project_gpu_ceiling_seconds': 3900}
        snap = resource_snapshot(ledger)
        self.assertEqual(snap['completed_gpu_seconds'] + snap['outstanding_gpu_seconds'] + snap['remaining_gpu_seconds'], 3900)
        ledger.reserve.assert_not_called(); ledger.reconcile.assert_not_called()

    def test_only_test_only_submission_command_with_typed_bp1_profile(self):
        r = {'account': 'synthetic', 'partition': 'synthetic', 'qos': 'synthetic', 'gres': 'gpu:a100_3g.40gb:1',
             'cpus': 4, 'memory_mib': 32768, 'walltime_seconds': 600, 'gpus': 1, 'nodes': 1, 'tasks': 1}
        profile = {'verified': True, 'ledger_path': CANONICAL_LEDGER, 'resources': r,
                   'scheduler_executables': {'sbatch': '/system/synthetic/sbatch'}}
        plan = {'formal_contract': VERSION, 'executable': False, 'mode': 'inference', 'resources': r}
        argv = submission_argv(plan, profile, repository='/synthetic/code', manifest='/synthetic/manifest', logs='/synthetic/logs')
        self.assertIn('--test-only', argv); self.assertIn('--no-requeue', argv)
        self.assertIn('--gres=gpu:a100_3g.40gb:1', argv)
        with self.assertRaises(ResourceError): submission_argv({**plan, 'executable': True}, profile, repository='/code', manifest='/manifest', logs='/logs')
        bad = copy.deepcopy(plan); bad['resources']['memory_mib'] = 65536
        with self.assertRaises(ResourceError): submission_argv(bad, profile, repository='/code', manifest='/manifest', logs='/logs')

    def test_sbatch_shell_syntax_and_no_submit_command(self):
        path = Path(__file__).resolve().parents[1]/'scripts/slurm/bp1_formal_v2.sbatch'
        subprocess.run(['bash', '-n', str(path)], check=True)
        self.assertNotIn('sbatch ', path.read_text()); self.assertNotIn('srun ', path.read_text())


if __name__ == '__main__': unittest.main()
