import unittest
from copy import deepcopy

from schema_study.execution.axis_compatibility import FIELDS, MODES, compare, feasibility
from schema_study.granularity_analysis.sentence_strata import strata, break_even


class AxisChecks(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(example_id=str(i), qwen_input_ids=[1]*32) for i in range(16)]
        self.records = [dict(request_id=str(i), input_sha256=str(i), generated_ids=[1, 2],
                             raw='bad', finish_reason='eos', output_complete=True,
                             parsed={'status': 'invalid'}) for i in range(16)]

    def test_all_fields_including_invalid(self):
        self.assertTrue(compare(self.rows, self.records, self.records))
        for field in FIELDS:
            copy = deepcopy(self.records)
            copy[7][field] = None
            if field == 'request_id':
                with self.assertRaises((ValueError, RuntimeError)):
                    compare(self.rows, self.records, copy)
            else:
                self.assertFalse(compare(self.rows, self.records, copy))

    def test_speed_does_not_override_disagreement(self):
        data = {k: dict(records=deepcopy(self.records), batch_seconds=[.2]*(8 if k=='batch2' else 16),
                        end_to_end_seconds_with_warmup=7.) for k in MODES}
        panel = dict(development=self.rows, inventory={k: dict(input=dict(count=100, total=3200, p95=32, max=42))
                                                     for k in ('biored/dev','biored/test','bc8/bc8')})
        self.assertTrue(feasibility(data, panel, 90)['batch2']['eligible'])
        data['pretokenised']['records'][2]['parsed'] = {}
        self.assertFalse(feasibility(data, panel, 90)['batch2']['eligible'])
        data['original']['end_to_end_seconds_with_warmup'] = 80.
        self.assertFalse(feasibility(data, panel, 90)['original']['eligible'])

    def test_disjoint_unknowns(self):
        gold = dict(entity_a_type='x', entity_b_type='y', relations=[])
        r = dict(dataset='x', native={p: dict(gold=gold, prediction=None) for p in ['P0','P3']},
                 mentions=2, cooccurrence=0, distance=None, w=None)
        a = [x for x in strata([r]) if x['axis']=='all']
        self.assertEqual({x['distance'] for x in a}, {'unknown','total'})
        self.assertTrue(all(x['fine_unavailable']==1 and 'fine_tn' not in x for x in a))
        with self.assertRaises(ValueError):
            strata([dict(r, w=1)])
        self.assertIsNone(break_even(0, 0))
        self.assertAlmostEqual(break_even(.8, .6), .75)
