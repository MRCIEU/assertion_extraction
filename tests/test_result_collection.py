import copy
import unittest
from test_formal_evaluation_v2 import schema, gold, perfect
from schema_study.extraction_evaluation.result_collection import collect_results


class CollectionTests(unittest.TestCase):
    def report(self, predictions):
        return collect_results(gold(), predictions, gold(), schema(), 'NATIVE', 'POLARITY',
                               group='C', projections=[('ROOT', 'RELATED')])

    def test_support_multilabel_and_projection(self):
        r = self.report(perfect())
        self.assertEqual(r['training_entity_support'], {'Gene': 3, 'Disease': 3})
        self.assertEqual(r['training_predicate_support'], {'Positive': 2, 'Negative': 1})
        self.assertEqual(r['predicates']['Positive']['predicted'], 2)
        self.assertEqual(r['conditional_predicate']['included'], 2)
        self.assertEqual(r['relation_existence']['negative']['negative'], 1)
        self.assertEqual(r['common_projections']['ROOT/RELATED']['metrics']['strict_assertion']['support'], 2)

    def test_invalid_remains_unavailable(self):
        p = perfect(); p[0] = {'example_id': '0', 'raw_output': 'bad'}
        r = self.report(p)
        self.assertEqual(r['relation_existence']['positive']['unavailable'], 1)
        self.assertEqual(r['relation_existence']['positive']['negative'], 0)
        self.assertEqual(r['predicates']['Positive']['fn'], 1)
        self.assertEqual(r['conditional_predicate']['included'], 1)

    def test_reversed_endpoint_policy_shared(self):
        p = perfect(); p[0].update(entity_a_id='d0', entity_b_id='g0')
        p[0]['prediction'].update(entity_a_type='Disease', entity_b_type='Gene')
        r = self.report(p)
        self.assertEqual(r['predicates']['Positive']['strict_joint']['f1'], 1)
        self.assertTrue(all(c['gold'] == c['predicted'] for c in r['entity_confusions']))

    def test_incomplete_duplicate_and_wrong_identity_rejected(self):
        bad = perfect(); bad[0]['source_sha256'] = 'wrong'
        for p in (perfect()[:-1], perfect() + [copy.deepcopy(perfect()[0])], bad):
            with self.assertRaises(ValueError): self.report(p)

    def test_zero_prediction_is_not_zero_support(self):
        p = perfect()
        for row in p: row['prediction']['relations'] = []
        r = self.report(p)
        self.assertEqual(r['predicates']['Negative']['support'], 1)
        self.assertEqual(r['predicates']['Negative']['predicted'], 0)
        self.assertFalse(r['predicates']['Negative']['unsupported_in_evaluation'])
