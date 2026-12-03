"""Run tensor/cache tests in a child process, preserving model-free import gates."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


class IsolatedTransformerChecks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('transformers') and importlib.util.find_spec('torch'),
                         'Run in the pinned CPU environment')
    def test_pinned_library_cpu_mechanics(self):
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('efficiency_transformers_checks.py')),
                                 '-v'], capture_output=True, text=True, timeout=120,
                                env={**os.environ, 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'})
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn('Ran 6 tests', result.stderr)
        self.assertIn('OK', result.stderr)
