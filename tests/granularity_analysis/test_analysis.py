"""Only synthetic data. No model execution."""
import unittest
import numpy as np
from schema_study.granularity_analysis.metrics import counts
from schema_study.granularity_analysis.groups import paired, split_group, describe
from schema_study.granularity_analysis.structure import targets, audit_text, audit_entities
from schema_study.models.joint_encoder import window_ranges
from schema_study.analysis.paired_cohorts import entropy


def pred(gold,predicted,same=True):
    def make(labels,match):
        return dict(entity_a_type='a',entity_b_type='b' if match else 'c',relations=labels)
    return dict(gold=make(gold,True),prediction=None if predicted is None else make(predicted,same))


class MetricTests(unittest.TestCase):
    def test_partial_is_not_exact(self):
        d=counts([pred(['A'],['A','B']),pred(['B'],['A']),pred(['B'],['B'],False)])
        self.assertEqual([d[k] for k in ['binary_tp','positive_exact','label_tp','strict_tp','partial_hits']],[3,1,2,1,1])

    def test_multiple_gold(self):
        d=counts([pred(['A','B'],['A','B']),pred(['B','C'],['B'])])
        self.assertEqual([d[k] for k in ['binary_tp','label_tp','positive_exact','excess_hits','partial_hits']],[2,3,1,1,1])

    def test_invalid_is_not_negative(self):
        d=counts([pred([],None),pred(['P'],None),pred([],[])])
        self.assertEqual((d['unavailable'],d['binary_tn'],d['binary_fn'],d['joint_exact']),(2,1,1,1))
        self.assertNotEqual(d['entity_correct']/6,2*d['entity_correct']/(6+2))

    def test_cohorts(self):
        self.assertEqual([split_group(a,b) for a in (True,False) for b in (True,False)],
                         ['both','P0_only','P3_only','neither'])

    def test_document_bootstrap(self):
        rows=[dict(document_id='1',cohort='P0_only')]*3+[dict(document_id='2',cohort='P3_only')]
        a=paired(rows,13,2000)
        self.assertEqual(a,paired(rows,13,2000))
        s=a['strata']['all']['all']
        self.assertEqual((s['n'],s['docs'],s['delta'],s['ci']),(4,2,.5,[-1,1]))

    def test_no_false_precision(self):
        s=paired([dict(document_id='1',cohort='P3_only')],13,100)['strata']['all']['all']
        self.assertIsNone(s['ci'])
        self.assertIsNone(describe([])['binary']['same_sentence']['fraction'])

    def test_concepts(self):
        weights={('a','A'):4,('b','A'):1}
        levels=[dict(level_id='E'+str(i),categories=[dict(label=x,residual=False) for x in labels])
                for i,labels in enumerate([['root'],['x','y']])]
        s=audit_entities(levels,{('a','A'):['root','x'],('b','A'):['root','y']},{'biored/train':weights},
                         {'biored/train':{'E0':{'entropy':0},'E1':{'entropy':entropy(weights)}}})['biored/train']['E1']
        self.assertEqual((s['assignments']['all']['refined'],s['concepts']['all']['refined']),(5,2))


class WindowTests(unittest.TestCase):
    def test_crossing_overlap(self):
        ids=list(range(511))
        windows=[dict(source_start=i,source_end=j,input_ids=[-1]+ids[i:j]+[-2]) for i,j in window_ranges(511)]
        x=dict(input_ids=ids,token_count=511,windows=windows,window_count=2,processed_tokens=579)
        audit_text(x)
        self.assertEqual(targets([[450]],windows),{0,1})
        windows[-1]['input_ids'][1]=0
        with self.assertRaises(AssertionError):audit_text(x)

    def test_linear_head_schema_offset(self):
        # Algebraic fixture only. An affine head sees the same shift for every pair.
        rng=np.random.default_rng(13)
        a,b,doc=rng.normal(size=(3,5,7))
        weight=rng.normal(size=(35,8))
        def score(schema):
            return np.concatenate([a,b,a*b,abs(a-b),(doc+schema)/2],axis=1)@weight
        change=score(np.ones(7))-score(np.zeros(7))
        np.testing.assert_allclose(change,np.tile(weight[-7:].sum(0)/2,(5,1)),atol=1e-12)

    def test_shared_dropout_counterexample(self):
        # Sharing one realisation would change both the loss and the gradient.
        x=np.array([1.,3.])
        def grad(mask):
            return float(np.mean(2*(mask-x)*mask))
        self.assertNotEqual(grad(np.array([2.,0.])),grad(np.array([2.,2.])))
