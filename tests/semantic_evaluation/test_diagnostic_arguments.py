"""Exercise the real CLI without executing the model or creating a result."""
import contextlib
import io
from pathlib import Path
import runpy
import unittest


class Arguments(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2]/"scripts/semantic_evaluation/diagnostics_cpu.py"
        self.parse = runpy.run_path(str(path))["arguments"]

    def test_approved_shapes_match(self):
        expected = dict(package=Path("a"), receipt=Path("b"), output=Path("c"))
        self.assertEqual(self.parse(["a","b","c"]), expected)
        self.assertEqual(self.parse(["--package","a","--receipt","b","--output","c"]), expected)

    def test_reject_mixed_duplicate_missing_or_abbreviated_bindings(self):
        for args in (["a","b"], ["a","b","c","--output","x"],
                     ["--package","a","--receipt","b","--output","c","--output","c"],
                     ["--package","a","--receipt","b"], ["--p","a","--receipt","b","--output","c"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(args)
