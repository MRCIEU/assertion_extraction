"""SYNTHETIC ONLY: analysis contracts, paired estimands and artifact reuse."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from schema_study.design.joint_contract import EXECUTION_FIELDS, identity
from schema_study.legacy.two_setting_analysis import (
    analysis_rows, evaluate_cell, planned_matrix, mapped_cell, shared_targets,
    semantic_summary, document_metric_blocks, certainty_outcome_rows)
from schema_study.legacy.two_setting_statistics import (
    primary_comparisons, pooled_f1, paired_document_contrast, paired_randomisation,
    holm_family, certainty_population, certainty_curves, fit_certainty_association,
    fixed_document_sample)
from schema_study.legacy.historical_reporting import consolidate, sha256, markdown_tables


def fixture():
    schema = {'schema_id': 'SYNTHETIC-schema', 'levels': [
        {'level_id': 'E0', 'categories': [{'category_id': 'root', 'label': 'Entity', 'parent_id': None}]},
        {'level_id': 'E2', 'categories': [{'category_id': 'a', 'label': 'A', 'parent_id': 'root', 'native': 'GeneOrGeneProduct'},
                                       {'category_id': 'b', 'label': 'B', 'parent_id': 'root', 'native': 'DiseaseOrPhenotypicFeature', 'residual': True}]}],
        'predicate_levels': [
            {'level_id': 'P0', 'categories': [{'label': 'Any', 'fine_members': ['X', 'Y']}]},
            {'level_id': 'P3', 'categories': [{'label': 'X', 'fine_members': ['X']}, {'label': 'Y', 'fine_members': ['Y']}]}]}
    refs, candidates, predictions, expected = [], [], [], {}
    for i in range(3):
        ref = dict(request_id='synthetic-r'+str(i), candidate_id='synthetic-c'+str(i), dataset='SYNTHETIC', split='test',
                   document_id='synthetic-d'+str(i//2), condition='E2/P3', schema_id=schema['schema_id'],
                   population_id='SYNTHETIC-population', source_sha256='synthetic-source', prompt_sha256='synthetic-prompt', entity_a_id='synthetic-a', entity_b_id='synthetic-b',
                   target={'entity_a_type': 'A', 'entity_b_type': 'B', 'relations': ['X', 'Y'] if i == 0 else []})
        refs.append(ref)
        candidates.append({**ref, 'native_a': 'GeneOrGeneProduct', 'native_b': 'DiseaseOrPhenotypicFeature'})
        execution = {k: 'synthetic-'+k for k in EXECUTION_FIELDS}
        execution.update(learning_setting='zero_shot', adapter_sha256=None, seed=13)
        expected[ref['request_id']] = execution
        predictions.append({**ref, 'status': 'valid_positive' if i == 0 else 'valid_negative',
                            'prediction': ref['target'], 'execution': execution, 'execution_status': 'completed', 'output_complete': True})
    return schema, refs, candidates, predictions, expected


class AnalysisContractTest(unittest.TestCase):
    def test_matrix_is_unexecuted_not_zero(self):
        matrix = planned_matrix()
        self.assertEqual(len(matrix), 96)
        self.assertEqual({r['split'] for r in matrix if r['dataset'] == 'bc8'}, {'bc8'})
        self.assertTrue(all(x['metrics'] is None and x['run_state'] == 'unexecuted' for x in matrix))
        self.assertEqual(len(primary_comparisons()), 10)

    def test_bindings_missing_and_semantic_identity(self):
        s, r, c, p, e = fixture()
        rows = analysis_rows(r, p[:1], c, s, setting='zero_shot', expected_executions=e)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]['status'], 'missing_prediction')
        self.assertIsNone(rows[1]['predicted_relation_labels'])
        self.assertIsNone(rows[1]['prediction_identity'])
        self.assertNotIn('raw_output', rows[0])
        self.assertIsNone(rows[0]['semantic_measurement_availability'])
        bad = copy.deepcopy(p); bad[0]['population_id'] = 'wrong'
        with self.assertRaises(ValueError): analysis_rows(r, bad, c, s, setting='zero_shot', expected_executions=e)
        with self.assertRaises(ValueError): analysis_rows(r, p+p[:1], c, s, setting='zero_shot', expected_executions=e)
        with self.assertRaises(ValueError): analysis_rows(r, p, c, s, setting='mixed_schema_lora', expected_executions=e)
        with self.assertRaises(ValueError): analysis_rows(r, p, c, s, setting='zero_shot', expected_executions=e,
            semantic_links={r[0]['request_id']: {'reference_identity': 'wrong'}})

    def test_fixed_denominators_and_e0(self):
        s, r, c, p, e = fixture()
        bad = copy.deepcopy(p[:1]); bad[0].update(status='incomplete_output', prediction=None)
        result = evaluate_cell(r, bad, s, run_state='complete')['metrics']
        self.assertEqual(result['population'], 3)
        self.assertEqual(result['predicates']['micro']['fn'], 2)
        self.assertEqual(result['entity_argument']['accuracy'], 0)
        self.assertEqual(result['incomplete_output_rate'], 1/3)
        self.assertEqual(result['failure_rates']['missing_prediction'], 2/3)
        self.assertIsNone(evaluate_cell(r, [], s, run_state='unexecuted')['metrics'])
        with self.assertRaises(ValueError): evaluate_cell(r, p, s, run_state='unexecuted')
        rr, pp = mapped_cell(r, p, s, target_entity='E0', target_predicate='P0')
        m = evaluate_cell(rr, pp, s, run_state='complete')['metrics']
        self.assertIsNone(m['entity_argument']); self.assertIsNone(m['document_entity'])
        self.assertIsNone(m['pair_typing_accuracy']); self.assertEqual(m['strict_typed_assertions']['tp'], 1)

    def test_integrated_strata_and_certainty_outcomes(self):
        s, r, c, p, e = fixture()
        metrics = evaluate_cell(r, p, s, run_state='complete', candidates=c)['metrics']
        self.assertIsNone(metrics['typing_strata']['typing']['native:CellLine']['accuracy'])
        links = {ref['candidate_id']: [dict(reference_identity=identity(ref), correspondence_identity='SYNTHETIC',
                 source_finding_id='SYNTHETIC-f', sentence_ids=['s'], localisation_status='single_sentence',
                 certainty=4., truncated=False)] for ref in r}
        outputs = certainty_outcome_rows(r, p, s, setting='zero_shot', correspondences=links)
        self.assertEqual(outputs[0]['strict_correct'], 1)
        failed = certainty_outcome_rows(r, [], s, setting='zero_shot', correspondences=links)
        self.assertEqual(failed[0]['existence_correct'], 0)
        self.assertEqual(failed[0]['strict_correct'], 0)
        self.assertEqual(len(failed), len(r))

    def test_common_space_deduplicates_and_pairs_exactly(self):
        s, r, c, p, e = fixture()
        rr, pp = mapped_cell(r, p, s, target_entity='E2', target_predicate='P0')
        self.assertEqual(rr[0]['target']['relations'], ['Any'])
        self.assertEqual(pp[0]['prediction']['relations'], ['Any'])
        self.assertEqual(shared_targets(rr, copy.deepcopy(rr)), 3)
        with self.assertRaises(ValueError): shared_targets(rr, rr[:1])
        bad = copy.deepcopy(rr); bad[0]['target']['relations'] = []
        with self.assertRaises(ValueError): shared_targets(rr, bad)
        with self.assertRaises(ValueError): mapped_cell(rr, pp, s, target_entity='E2', target_predicate='P3')
        blocks = document_metric_blocks({'left': {'references': r, 'predictions': p, 'run_state': 'complete'},
                                         'right': {'references': r, 'predictions': [], 'run_state': 'complete'}}, s,
                                         target_entity='E2', target_predicate='P0')
        self.assertEqual(len(blocks), 2)
        self.assertEqual(pooled_f1([x['left'] for x in blocks.values()], 'strict_typed_assertions'), 1)
        self.assertEqual(pooled_f1([x['right'] for x in blocks.values()], 'strict_typed_assertions'), 0)

    def test_semantic_availability_and_extra_positive(self):
        rows = [dict(finding_id='SYNTHETIC-f1', role='prediction', measurement_identity='SYNTHETIC-m',
                     correspondence_identity='SYNTHETIC-c', denominator=2, covered=1, assertion_exists=True,
                     atom_judgments=[{'atom_id': 'a', 'label': 'entailment'}, {'atom_id': 'b', 'label': 'neutral'}],
                     availability='available', operational_residual_exclusions=1),
                dict(finding_id='SYNTHETIC-f2', role='prediction', measurement_identity='SYNTHETIC-m2',
                     correspondence_identity='SYNTHETIC-c', denominator=2, covered=0, assertion_exists=False,
                     atom_judgments=[], availability='no_assertion', operational_residual_exclusions=0)]
        for row in rows:
            row.update(analysis_condition='SYNTHETIC-E2/P3', dataset='SYNTHETIC', split='test', population_id='SYNTHETIC-p', schema_id='SYNTHETIC-s')
        result = semantic_summary(rows, expected_finding_ids=['SYNTHETIC-f1', 'SYNTHETIC-f2'], role='prediction')
        self.assertEqual(result['coverage']['conditional_completeness'], .5)
        self.assertEqual(result['coverage']['overall_information_coverage'], .25)
        self.assertEqual(result['support']['score'], .5)
        extra = {**rows[0], 'finding_id': 'SYNTHETIC-extra', 'atom_judgments': [],
                 'availability': 'unlocalisable', 'unlocalisable_positive': True}
        result = semantic_summary(rows, expected_finding_ids=['SYNTHETIC-f1', 'SYNTHETIC-f2'],
                                  role='prediction', additional_predicted_positives=[extra])
        self.assertIsNone(result['support']['score'])
        self.assertEqual(result['unlocalisable_predicted_positives'], 1)
        self.assertEqual(result['coverage']['overall_information_coverage'], .25)
        rows[1]['denominator'] = None
        self.assertIsNone(semantic_summary(rows, expected_finding_ids=['SYNTHETIC-f1','SYNTHETIC-f2'], role='prediction')['coverage']['overall_information_coverage'])
        with self.assertRaises(ValueError): semantic_summary(rows[:1], expected_finding_ids=['SYNTHETIC-f1','SYNTHETIC-f2'], role='prediction')


class StatisticsTest(unittest.TestCase):
    def test_pooled_not_average_f1(self):
        blocks = [{'m': {'tp': 10, 'fp': 0, 'fn': 0}}, {'m': {'tp': 0, 'fp': 0, 'fn': 1}}]
        self.assertAlmostEqual(pooled_f1(blocks, 'm'), 20/21)
        self.assertNotEqual(pooled_f1(blocks, 'm'), .5)

    def test_paired_bootstrap_and_interaction(self):
        docs = {str(i): dict(a=i, b=i, c=2*i, d=2*i) for i in range(5)}
        stat = lambda x: sum(x)/len(x)
        result = paired_document_contrast(docs, coefficients={'a': 1, 'b': -1}, statistic=stat, draws=50)
        self.assertEqual(result['ci95_pointwise'], [0, 0])
        interaction = paired_document_contrast(docs, coefficients={'a': 1, 'b': -1, 'c': -1, 'd': 1}, statistic=stat, draws=50)
        self.assertEqual(interaction['ci95_pointwise'], [0, 0])
        self.assertEqual(paired_randomisation(docs, left='a', right='b', statistic=stat, draws=50)['p_two_sided'], 1)
        with self.assertRaises(ValueError): paired_document_contrast({'d': dict(a=1)}, coefficients={'a': 1, 'b': -1}, statistic=stat)

    def test_holm_fixed_family(self):
        result = holm_family({'a': .01, 'b': .04, 'c': .2}, expected_ids=['a','b','c'])
        self.assertEqual(result['adjusted_p'], {'a': .03, 'b': .08, 'c': .2})
        self.assertEqual(holm_family({'a': None}, expected_ids=['a'])['status'], 'incomplete_family')
        with self.assertRaises(ValueError): holm_family({'a': .01}, expected_ids=['a','b'])

    def certainty_rows(self):
        return [dict(dataset='SYNTHETIC', document_id='d', candidate_id='c', source_finding_id='f',
                     correspondence_identity='accepted-synthetic', condition='E2/P3', learning_setting=s,
                     gold_positive=True, sentence_ids=['s'], localisation_status='single_sentence',
                     certainty=6., truncated=False, existence_correct=1, predicate_correct=0, strict_correct=0)
                for s in ('zero_shot','mixed_schema_lora')]

    def test_certainty_subset_no_sentence_aggregation(self):
        rows = self.certainty_rows()
        self.assertEqual(certainty_population(rows)['eligible_candidates'], 1)
        self.assertEqual(certainty_curves(rows)[0]['bin_lower'], 5)
        self.assertEqual(fit_certainty_association(rows)['status'], 'not_estimable')
        rows[0]['sentence_ids'] = ['s','t']
        self.assertEqual(certainty_population(rows)['exclusion_counts'], {'not_uniquely_single_sentence': 1})
        rows = self.certainty_rows(); rows[0]['certainty'] = 5.
        with self.assertRaises(ValueError): certainty_population(rows)
        with self.assertRaises(ValueError): certainty_population(self.certainty_rows()[:1])

    def test_outcome_independent_document_sample(self):
        a = fixed_document_sample(['a','b','c'], size=2, seed=1, population_identity='SYNTHETIC')
        b = fixed_document_sample(['c','a','b'], size=2, seed=1, population_identity='SYNTHETIC')
        self.assertEqual(a, b)


class SourceReuseTest(unittest.TestCase):
    def test_adjacent_accepted_tables_keep_separate_schemas(self):
        text = '## 3. Synthetic\n| a | b |\n|---|---|\n| x | 1 |\n| a | b | c |\n|---|---|---|\n| y | 2 | 3 |\n'
        tables = markdown_tables(text)
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0]['rows'], [{'a':'x','b':'1'}])
        self.assertEqual(tables[1]['rows'], [{'a':'y','b':'2','c':'3'}])

    def test_unescaped_native_pair_is_losslessly_preserved(self):
        text = '## 3. Synthetic\n| native_pair | before |\n|---|---|\n| ChemicalEntity|ChemicalEntity | 1 |\n'
        table = markdown_tables(text)[0]
        self.assertEqual(table['rows'], [{'native_pair':'ChemicalEntity|ChemicalEntity','before':'1'}])
        self.assertIn('ChemicalEntity\\|ChemicalEntity', table['markdown'])
        self.assertTrue(table['presentation_repairs'])
        missing = markdown_tables(text.replace('ChemicalEntity|ChemicalEntity', 'ChemicalEntity|unavailable'))[0]
        self.assertEqual(missing['rows'][0]['native_pair'], 'ChemicalEntity|unavailable')
        with self.assertRaises(ValueError):
            markdown_tables(text.replace('ChemicalEntity|ChemicalEntity', 'unrecognised|value'))

    def test_manifest_binding_and_byte_identical_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); schema, *_ = fixture()
            (root/'schema.json').write_text(json.dumps(schema))
            (root/'report.md').write_text('## 2. SYNTHETIC science\n\n| x | y |\n|---|---|\n| a | 2 |\n')
            files = {name: sha256(root/name) for name in ('schema.json','report.md')}
            (root/'manifest.json').write_text(json.dumps({'files': files}))
            spec = {'sources': [dict(stage='SYNTHETIC', role='fixture', root=str(root), manifest=str(root/'manifest.json'),
                manifest_sha256=sha256(root/'manifest.json'), files_key='files', assets=[
                    dict(key='schema.json', destination='schema.json', use='current_schema'),
                    dict(key='report.md', destination='report.md', use='integrated_report')])]}
            result = consolidate(spec, root/'out')
            self.assertEqual(result['reused_assets'], 2)
            self.assertEqual((root/'out/report.md').read_bytes(), (root/'report.md').read_bytes())
            self.assertEqual(markdown_tables((root/'report.md').read_text())[0]['rows'], [{'x': 'a', 'y': '2'}])
            with self.assertRaises(ValueError): consolidate(spec, root/'out')
            (root/'schema.json').write_text('{}')
            with self.assertRaises(ValueError): consolidate(spec, root/'bad')


if __name__ == '__main__':
    unittest.main()
