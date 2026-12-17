"""Synthetic identity, import, CLI and recovery checks; no model construction."""
import ast
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ConsolidationTests(unittest.TestCase):
    def test_all_legacy_modules_resolve_to_single_implementation(self):
        # Import probes run in a separate process: historical optional libraries
        # must not contaminate tests of the execution gates' lazy imports.
        code = """import importlib, json, pathlib, faulthandler
faulthandler.dump_traceback_later(45, repeat=False)
mapping=json.loads(pathlib.Path('docs/module_compatibility.json').read_text())['aliases']
for old,new in mapping.items():
    print(old, flush=True)
    assert importlib.import_module(old) is importlib.import_module(new), old
faulthandler.cancel_dump_traceback_later()
print(len(mapping))
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
            env={**os.environ, 'PYTHONPATH': str(ROOT/'src'), 'CUDA_VISIBLE_DEVICES': ''},
            capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])

    def test_frozen_scientific_functions_and_configuration_bytes(self):
        frozen = json.loads((ROOT/'tests/fixtures/scientific_identity.json').read_text())
        for row in frozen['symbols']:
            module = importlib.import_module(row['module'])
            node = ast.parse(inspect.getsource(getattr(module, row['symbol']))).body[0]
            reverse = {v:k for k,v in json.loads((ROOT/'docs/module_compatibility.json').read_text())['aliases'].items()}
            for item in ast.walk(node):
                if isinstance(item, ast.ImportFrom) and item.module in reverse:
                    item.module = reverse[item.module]
            digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
            if (row['module'],row['symbol']) == ('schema_study.design.study_package','iter_examples'):
                # The only allowed change is the explicit optional candidate filter
                # introduced in 7ae3645. Pin both ASTs and also test slicing on a real
                # SQLite fixture in test_preliminary_granularity.
                self.assertEqual(digest, '97bda49baf98535f1f19b939ad34a58600a26f40af77508b286867c0eda714c3')
                # Remove only the independently pinned filter to verify the
                # original full-population AST against the untouched fixture.
                node.args.kwonlyargs.clear()
                node.args.kw_defaults.clear()
                section = next(x for x in node.body if isinstance(x,ast.Try))
                start = node.body.index(section)
                del node.body[start-3:start]
                loop = next(x for x in section.body if isinstance(x,ast.For))
                del loop.body[:2]
                section.body.pop()
                original = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                self.assertEqual(original, row['ast_sha256'])
            else:
                self.assertEqual(digest, row['ast_sha256'], row)
        for name, digest in frozen['files'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), digest, name)

    def test_legacy_checkpoint_class_lookup(self):
        from schema_study.execution.resource_contract import ResourceError
        legacy = pickle.loads(b'cschema_study.resource_contract\nResourceError\n(Vsynthetic recovery\ntR.')
        self.assertIs(type(legacy), ResourceError)
        self.assertEqual(str(legacy), 'synthetic recovery')

    def test_restricted_checkpoint_and_storage_locks_coexist(self):
        import numpy as np
        from schema_study.extraction import joint_extraction as tracks
        from schema_study.preservation.checkpoint_retention import inspect as inspect_checkpoint
        class State:
            def state_dict(self): return {'synthetic': 1}
            def load_state_dict(self, value, **kwargs): self.restored = value
        class SyntheticIO:
            loads = []
            @staticmethod
            def save(value, path): Path(path).write_bytes(pickle.dumps(value))
            @classmethod
            def load(cls, path, *, map_location, weights_only):
                cls.loads.append(weights_only)
                return pickle.loads(Path(path).read_bytes())
        model, optimizer, scheduler = State(), State(), State()
        rng = {'numpy': ('MT19937', np.array([1, 2], dtype=np.uint32), 0, 0, 0)}
        with tempfile.TemporaryDirectory() as folder:
            header = tracks.checkpoint_header('synthetic-binding', 1, 0, 16, 10, 'synthetic-order')
            with patch.object(tracks, '_capture_rng', return_value=rng):
                checkpoint = tracks._save_checkpoint(folder, header, model, optimizer, scheduler, 'C', SyntheticIO, restricted_state=True)
            self.assertTrue((checkpoint/'COMPLETE').is_file())
            stored_header = inspect_checkpoint(checkpoint)['header']
            self.assertEqual({k:stored_header[k] for k in header}, header)
            self.assertIn('retention_protocol', stored_header)
            with patch.object(tracks, '_restore_rng') as restored:
                result = tracks._load_checkpoint(checkpoint, 'synthetic-binding', 10, 'synthetic-order', model, optimizer, scheduler, 'C', SyntheticIO, restricted_state=True)
                np.testing.assert_array_equal(restored.call_args.args[0]['numpy'][1], rng['numpy'][1])
            self.assertEqual(result, stored_header)
            self.assertEqual(SyntheticIO.loads, [True, True])
            self.assertEqual(model.restored, model.state_dict())

    def test_repository_roots_survive_relocation(self):
        from schema_study.execution import paths, site_paths
        self.assertEqual(paths.CODE_ROOT, ROOT)
        self.assertEqual(site_paths.CODE_ROOT, ROOT)
        for path in ('/UNCONFIGURED/project-ledger.PRIVATE.json', 'relative'):
            with self.assertRaises(ValueError): site_paths.require_configured(path)

    def test_cli_help_matches_legacy(self):
        pairs = [('formal_package_v2', 'design.study_package'), ('formal_evaluation_v2', 'extraction_evaluation.joint_scoring'), ('formal_analysis_v2', 'analysis.condition_comparisons')]
        env = {**os.environ, 'PYTHONPATH': str(ROOT/'src'), 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': ''}
        for old, new in pairs:
            outputs = []
            for module in (old, new):
                run = subprocess.run([sys.executable, '-m', 'schema_study.'+module, '--help'], env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(run.returncode, 0, run.stderr)
                outputs.append(run.stdout.replace(old+'.py', 'COMMAND').replace(new.rsplit('.', 1)[-1]+'.py', 'COMMAND'))
            self.assertEqual(' '.join(outputs[0].split()), ' '.join(outputs[1].split()))

    def test_active_readme_links(self):
        files = [ROOT/'README.md', *(ROOT/x/'README.md' for x in ['docs','scripts','tests','configs','prompts','src/schema_study'])]
        for path in files:
            for target in re.findall(r'\[[^\]]+\]\(([^\s)]+)\)', path.read_text()):
                if '://' in target or target.startswith(('#', 'mailto:')): continue
                self.assertTrue((path.parent/target.split('#')[0]).exists(), (path, target))

    def test_runtime_seals_semantic_output_on_backend_failure(self):
        from contextlib import nullcontext, ExitStack
        from types import SimpleNamespace
        from unittest.mock import Mock
        from schema_study.execution import bp1_runtime as runtime, runtime_binding, bp1_smoke, smoke_observation
        calls = []
        binding = SimpleNamespace(task={},
            claim_existing_reservation=Mock(return_value=nullcontext()),
            validate_environment=lambda: calls.append('environment'),
            validate_allocation=lambda *a: calls.append('allocation'),
            validate_assets=lambda: calls.append('assets'),
            prepare_task=lambda: [{'request_id':'synthetic'}], seal_results=Mock())
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            path=Path(folder)/'manifest.json'; output=Path(folder)/'output'
            path.write_text(json.dumps({'mode':'inference','python':sys.executable,'resources':{'gpus':0},'output_dir':str(output)}))
            stack.enter_context(patch.object(sys,'argv',['runtime','inference',str(path)]))
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'123'}))
            stack.enter_context(patch.dict(sys.modules,{'torch':None}))
            stack.enter_context(patch.object(runtime,'manifest_check'))
            stack.enter_context(patch.object(runtime,'file_checks',return_value={'environment':{'scheduler_executables':{'scontrol':'/synthetic/scontrol'}}}))
            stack.enter_context(patch.object(runtime.subprocess,'check_output',return_value='TimeLimit=00:02:00 RunTime=00:00:00'))
            stack.enter_context(patch.object(runtime.signal,'signal'))
            stack.enter_context(patch.object(runtime_binding,'integrate',return_value=binding))
            stack.enter_context(patch.object(smoke_observation,'SmokeObservation'))
            stack.enter_context(patch.object(bp1_smoke,'execute_backend',side_effect=RuntimeError('synthetic failure')))
            with self.assertRaisesRegex(RuntimeError,'synthetic failure'): runtime.main()
            self.assertEqual(calls,['environment','allocation','assets'])
            binding.seal_results.assert_called_once_with(output,[{'request_id':'synthetic'}])
            binding.claim_existing_reservation.assert_called_once()
