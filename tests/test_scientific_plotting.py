"""SYNTHETIC ONLY; optional installed matplotlib required, never downloaded."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from schema_study.legacy.historical_reporting import plot, synthetic_gallery


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'matplotlib unavailable in this interpreter')
class PlotTest(unittest.TestCase):
    def test_missing_cells_not_zero_and_duplicate_rejected(self):
        spec = dict(kind='heatmap', x='P', y='E', value='score', x_order=['P0','P1'], y_order=['E0','E1'], title='SYNTHETIC')
        rows = [dict(P='P0', E='E0', score=0.), dict(P='P1', E='E0', score=None)]
        with tempfile.TemporaryDirectory() as directory:
            result = plot(rows, spec, Path(directory)/'heatmap', synthetic=True)
            self.assertEqual(result['unavailable'], 3)
            self.assertTrue(result['synthetic'])
            self.assertTrue(all(Path(x).stat().st_size > 1000 for x in result['files']))
            with self.assertRaises(ValueError): plot(rows+rows[:1], spec, Path(directory)/'bad', synthetic=True)

    def test_all_future_templates_render(self):
        with tempfile.TemporaryDirectory() as directory:
            results = synthetic_gallery(directory)
            self.assertEqual(len(results), 7)
            self.assertTrue(all(r['synthetic'] for r in results))
            self.assertEqual(len(list(Path(directory).glob('*.png'))), 7)
            self.assertEqual(len(list(Path(directory).glob('*.pdf'))), 7)


if __name__ == '__main__':
    unittest.main()
