"""Synthetic 72-slot correspondence and deduplication; no models or real text."""
import copy
import tempfile
import unittest
from pathlib import Path

from schema_study.semantics.semantic_evaluation import MeasurementCache, stable_hash
from schema_study.semantics.evaluation_population import (
    GROUPS, FORMAL_VERSION, bind_formal_matrix, prediction_occurrence,
    observed_positive_union, bind_frozen_reference_sample,
    deduplicate_measurements, incremental_workload,
)
from schema_study.semantics.semantic_sampling import stratified_sample, PROTOCOL


def matrix():
    return [{'condition_id':f'formal-v2.{g}.E{e}.P{p}', 'group':g,
             'model_id':model,'model_revision':revision,'learning_strategy':strategy,
             'entity_level':f'E{e}','predicate_level':f'P{p}',
             'task_version':FORMAL_VERSION,'schema_id':'synthetic-schema',
             'protocol_sha256':'synthetic-protocol','dataset_versions':{'biored':'synthetic'}}
            for g,(model,revision,strategy) in GROUPS.items() for e in range(6) for p in range(4)]


def candidate(cid='synthetic-candidate'):
    return {'candidate_id':cid, 'document_id':'synthetic-document', 'dataset':'biored',
            'split':'test','source_version':'synthetic-source','gold_fine_relations':[],
            'native_a':'Gene','native_b':'Disease'}


def binding():
    rows=matrix()
    return bind_formal_matrix(rows, expected_sha256=stable_hash(rows))


def output(c,b,slot,status='valid_negative'):
    condition=b['slots'][slot]
    execution={'execution_id':'synthetic-run-'+slot,'condition_id':slot,'model_id':condition['model_id'],
               'model_revision':condition['model_revision'],
               'adapter_identity':'synthetic-adapter-'+slot if condition['group']=='B' else 'none',
               'checkpoint_identity':'synthetic-checkpoint-'+slot,'configuration_sha256':'synthetic-config',
               'formal_condition_binding':'synthetic-binding-'+slot,
               'execution_receipt':{'synthetic':True},'data_identity':{'synthetic':True}}
    row={'condition_id':slot,'example_id':stable_hash([FORMAL_VERSION,slot,c['candidate_id']]),
         'status':status,'binding':execution['formal_condition_binding'],
         'prediction':{'relations':['Association'] if status=='valid_positive' else []}}
    return prediction_occurrence(row,c,b,slot,execution=execution)


class MatrixTests(unittest.TestCase):
    def test_exact_three_groups_and_frozen_models(self):
        b=binding()
        self.assertEqual(len(b['slots']),72)
        for mutator in ('missing','wrong_model','duplicate','nonmatching_cells'):
            rows=matrix()
            if mutator=='missing':rows.pop()
            if mutator=='wrong_model':rows[0]['model_id']='synthetic-foreign'
            if mutator=='duplicate':rows[0]=rows[1]
            if mutator=='nonmatching_cells':
                rows[-1].update(predicate_level='P99',condition_id='formal-v2.C.E5.P99')
            with self.assertRaises(ValueError):bind_formal_matrix(rows,expected_sha256=stable_hash(rows))

    def test_changed_matrix_hash_rejected(self):
        with self.assertRaises(ValueError):bind_formal_matrix(matrix(),expected_sha256='changed')

    def test_occurrence_retains_execution_but_source_identity_shared(self):
        b=binding();c=candidate()
        a=output(c,b,'formal-v2.A.E0.P0');q=output(c,b,'formal-v2.B.E0.P0')
        self.assertEqual(a['source_occurrence_id'],q['source_occurrence_id'])
        self.assertNotEqual(a['prediction_occurrence_id'],q['prediction_occurrence_id'])
        self.assertNotEqual(a['execution']['adapter_identity'],q['execution']['adapter_identity'])

    def test_missing_occurrence_is_not_an_absent_assertion(self):
        b=binding();r=prediction_occurrence(None,candidate(),b,'formal-v2.C.E0.P0')
        self.assertIsNone(r['execution']);self.assertIsNone(r['assertion_present'])
        self.assertEqual(r['status'],'missing_prediction')

    def test_foreign_condition_adapter_is_rejected(self):
        b=binding();c=candidate();slot='formal-v2.B.E0.P0'
        prior=output(c,b,slot)
        execution=copy.deepcopy(prior['execution']);execution['condition_id']='formal-v2.B.E1.P0'
        row={'condition_id':slot,'example_id':prior['example_id'],'status':'valid_negative',
             'binding':execution['formal_condition_binding'],'prediction':{'relations':[]}}
        with self.assertRaises(ValueError):prediction_occurrence(row,c,b,slot,execution=execution)

    def test_frozen_reference_sample_not_redrawn(self):
        candidates=[dict(candidate('synthetic-'+str(i)),gold_fine_relations=['Association']) for i in range(7)]
        old=stratified_sample(candidates)
        before=copy.deepcopy(old)
        attached=bind_frozen_reference_sample(old,binding())
        self.assertEqual(old,before)
        self.assertEqual(attached['sample'],before)
        self.assertEqual(PROTOCOL['matching'],'same selected candidates for all 24 E/P conditions and both settings')


class UnionTests(unittest.TestCase):
    def test_c_group_positive_enters_provisional_union(self):
        b=binding();c=candidate();rows=[output(c,b,'formal-v2.C.E0.P0','valid_positive')]
        result=observed_positive_union([c],b,rows)
        self.assertEqual(result['candidates'],[c]);self.assertTrue(result['provisional'])
        self.assertFalse(result['final_population_estimation_allowed'])
        self.assertEqual(result['missing_slots_by_candidate'][c['candidate_id']],71)
        with self.assertRaises(ValueError):observed_positive_union([c],b,rows,final=True)

    def test_72_terminal_slots_with_failure_preserve_uncertainty(self):
        b=binding();c=candidate();rows=[output(c,b,s) for s in b['slots']]
        rows[0]=prediction_occurrence(None,c,b,rows[0]['slot'])
        result=observed_positive_union([c],b,rows,final=True)
        self.assertTrue(result['terminal_matrix_complete'])
        self.assertEqual(result['unresolved_no_observed_positive_ids'],[c['candidate_id']])
        self.assertEqual(result['candidates'],[])
        self.assertEqual(result['status_counts']['missing_prediction'],1)

    def test_different_model_or_source_cannot_enter_slot(self):
        b=binding();c=candidate();row=output(c,b,'formal-v2.C.E0.P0')
        for field in ('model_revision','source_version','group'):
            bad=copy.deepcopy(row);bad[field]='changed'
            with self.assertRaises(ValueError):observed_positive_union([c],b,[bad])
        with self.assertRaises(ValueError):observed_positive_union([c],b,[row,row])


class CacheTests(unittest.TestCase):
    def test_exact_content_shared_across_groups_direction_not_shared(self):
        protocol={'model_id':'synthetic-evaluator','revision':'synthetic-revision','decision':'argmax'}
        rows=[{'stage':'nli','inputs':{'premise':'synthetic A','hypothesis':'synthetic B'},
               'protocol':protocol,'occurrence':{'group':g,'synthetic':True}} for g in 'ABC']
        rows.append({'stage':'nli','inputs':{'premise':'synthetic B','hypothesis':'synthetic A'},
                     'protocol':protocol,'occurrence':{'direction':'reverse','synthetic':True}})
        plan=deduplicate_measurements(rows,protocol)
        self.assertEqual(len(plan['requests']),2);self.assertEqual(len(plan['occurrences']),4)
        with tempfile.TemporaryDirectory() as temp:
            cache=MeasurementCache(Path(temp)/'synthetic.sqlite')
            cache.put(plan['requests'][0]['cache_key'],{'status':'synthetic-result'})
            work=incremental_workload(plan,cache)
            self.assertEqual(work['pending'],1);self.assertIsNone(work['pending_input_tokens'])
            self.assertIsNone(work['estimated_forward_seconds_known_requests'])
            self.assertFalse(work['complete_formal_workload_known']);cache.close()
        bad=copy.deepcopy(rows);bad[0]['protocol']={**protocol,'revision':'changed'}
        with self.assertRaises(ValueError):deduplicate_measurements(bad,protocol)


if __name__=='__main__':
    unittest.main()
