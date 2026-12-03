"""Synthetic denominator and population regression tests."""
import unittest
from schema_study.extraction_evaluation.joint_evaluation import evaluate
class EvalTest(unittest.TestCase):
    def test_invalid_is_not_correct_negative(self):
        rows=[{'request_id':str(i),'dataset':'synthetic','document_id':'d','entity_a_id':'a','entity_b_id':'b','target':{'entity_a_type':'A','entity_b_type':'B','relations':['R'] if i==0 else []}} for i in range(2)]
        r=evaluate(rows,[],['A','B'],['R'],entity_level='E2')
        self.assertEqual(r['population'],2);self.assertEqual(r['entity_argument']['accuracy'],0)
        self.assertEqual(r['predicates']['micro']['fn'],1);self.assertEqual(r['relation_exact_accuracy'],0)
        self.assertEqual(r['statuses'],{'missing_prediction':2})
        self.assertIsNone(evaluate(rows,[],['A','B'],['R'],entity_level='E0')['entity_argument'])
        with self.assertRaises(ValueError):evaluate(rows,[{'request_id':'extra'}],['A','B'],['R'],entity_level='E2')
    def test_common_space_only_rolls_up(self):
        from schema_study.extraction_evaluation.joint_evaluation import common_space
        schema={'levels':[{'level_id':'E0','categories':[{'category_id':'root','label':'Entity','parent_id':None}]},{'level_id':'E1','categories':[{'category_id':'a','label':'A','parent_id':'root'},{'category_id':'b','label':'B','parent_id':'root'}]}],
          'predicate_levels':[{'level_id':'P0','categories':[{'label':'Any','fine_members':['x','y']}]},{'level_id':'P1','categories':[{'label':'X','fine_members':['x']},{'label':'Y','fine_members':['y']}]}]}
        target={'entity_a_type':'A','entity_b_type':'B','relations':['X','Y']}
        self.assertEqual(common_space(schema,target,'E1','E0','P1','P0'),{'entity_a_type':'Entity','entity_b_type':'Entity','relations':['Any']})
        with self.assertRaises(ValueError):common_space(schema,target,'E0','E1','P0','P1')
