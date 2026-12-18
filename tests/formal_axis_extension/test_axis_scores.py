from unittest import TestCase
import numpy as np
from schema_study.analysis.axis_scores import (
    ranking, at_budget, measures, counts, draws, paired_values, contrast)


class Scores(TestCase):
    def test_ties(self):
        r = ranking([1,0,1,0],[2,1,1,-1])
        self.assertAlmostEqual(r['ap'], .5 + 1/3)
        self.assertEqual(at_budget(r,'count',2)['count'],1)
        self.assertEqual(at_budget(r,'fpr',.5)['recall'],1)

    def test_missing(self):
        for truth,x in [([1],[1]),([0,1],[1,np.nan]),([1,0],[1]),([0.5,1],[1,2])]:
            self.assertRaises(ValueError,ranking,truth,x)

    def test_shared_draws(self):
        d=draws(['a','b','a','b'],repeats=100)
        v=counts([1,1,0,0],[1,0,1,0])
        m=measures(paired_values(v,d))
        self.assertEqual(tuple(v.sum(0)),(1,1,1,1))
        self.assertEqual(m['f1'][0],.5)
        self.assertEqual(contrast(m,m)['recall']['ci'],[0,0])
        self.assertLess(contrast(m,m)['precision']['usable'],100)

    def test_max_predicate(self):
        logits=np.array([[-1.,-2.],[-2.,0.],[1.,-1.]])
        np.testing.assert_array_equal((logits>=0).any(axis=1),logits.max(axis=1)>=0)
        self.assertEqual(ranking([0,1,1],logits.max(axis=1))['ap'],1)
