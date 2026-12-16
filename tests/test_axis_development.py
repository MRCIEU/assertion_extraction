"""Synthetic tests. No live scheduler or model."""
import unittest
from unittest.mock import patch
from schema_study.analysis.paired_cohorts import paired_candidates, entropy, decompose
from schema_study.execution.axis_costs import forecast
from schema_study.execution.axis_submission import check_slot, release
from schema_study.execution.planned_continuation import validate_chain
from schema_study.semantics.reference_processing import outstanding, bounded_measurements
from schema_study.semantics.semantic_evaluation import nli_request, stable_hash


class Cohorts(unittest.TestCase):
    def test_coarse_has_no_fine_prediction(self):
        schema={'levels':[dict(level_id='E2',categories=[dict(label='X',category_id='x')])],
                'predicate_levels':[dict(level_id='P0',categories=[dict(label='any',fine_members=['a','b'])]),
                                    dict(level_id='P3',categories=[dict(label=x,fine_members=[x]) for x in 'ab'])]}
        row=dict(candidate_id='one',native={'P0':dict(gold=dict(relations=['any']),prediction=dict(relations=['any'])),
            'P3':dict(gold=dict(relations=['a']),prediction=dict(relations=['b']))})
        out={}
        x=list(paired_candidates(schema,[row],out,('P0','P3')))[0]
        self.assertEqual(x['projected'],{'P3->P0':['any']})
        self.assertIn('P3->P0:resolved',x['cohorts'])
        self.assertEqual(out['counts']['all_detect'],1)
        with self.assertRaises(ValueError):
            list(paired_candidates(schema,[row,row],{},('P0','P3')))
        row['native']['P3']['prediction']=None
        x=list(paired_candidates(schema,[row],{},('P0','P3')))[0]
        self.assertNotIn('coarse_only',x['cohorts'])

    def test_unrounded(self):
        def point(f):
            return dict(population_sha256='same',metrics=dict(strict_assertion=dict(f1=f),
                        predicate_classification=dict(micro=dict(f1=f))))
        r=dict(lower_triangular={'a':{'a':point(.64412)},'b':{'a':point(.58288),'b':point(.43634)}})
        x=next(decompose(r))
        self.assertAlmostEqual(x['projection'],.14654)
        self.assertAlmostEqual(x['independent'],.06124)
        self.assertEqual(entropy(dict(a=1,b=1,c=0)),1)
        r['lower_triangular']['a']['a']['population_sha256']='other'
        with self.assertRaises(ValueError):
            list(decompose(r))

    def test_cost(self):
        v={'biored/train':{'processed_tokens_with_window_overlap':{'total':282567*1170}}}
        stats={'encoder_by_condition':{'E2/P'+str(i):v for i in range(3)}}
        r=forecast(stats,'C','E2/P1')
        self.assertGreaterEqual(r['maximum_requested_seconds'],r['seconds']['conservative'])
        self.assertFalse(r['gpu_execution_authorised'])

    def test_resume(self):
        row={'candidate_id':'a'}
        self.assertEqual(list(outstanding([row],{'a':dict(binding=stable_hash(row),state='pending')})),[])
        with self.assertRaises(ValueError):
            list(outstanding([row,row],{}))

    def test_unavailable_and_pair_cap(self):
        self.assertEqual(bounded_measurements({1:{'validated_source':False}},{}),({},{1:None}))
        pairs=dict(pairs=[dict(atom_id='one',component='relation',primary_request=nli_request('a','b'))],
                   assertion_exists=True,denominator=1)
        plan={1:dict(validated_source=True,valid_positive=True,completeness=pairs,support=pairs)}
        self.assertEqual(len(bounded_measurements(plan,{})[0]),1)
        with self.assertRaises(ValueError):
            bounded_measurements(plan,{},spent=222)

    def test_disabled(self):
        with self.assertRaises(ValueError):
            release(dict(state='proposal'),submit=True)
        spec={'condition_id':'c'}
        slot=dict(enabled=False,automatic_retry=False,unit_id='u',resources={},requires_partial_predecessor=False,
                  specs=[spec],requires_hardware_receipt=False,requires_training_completion=False)
        p=dict(formal_conditions=[spec],resources={})
        q=dict(retry_of=[],unit_ids=['u'])
        check_slot(slot,p,q)
        p['formal_conditions']=[dict(spec,resume='unexpected')]
        with self.assertRaises(ValueError):
            check_slot(slot,p,q)

    def test_multiple_settled_boundaries(self):
        docs={'p':dict(predecessor_execution_id='b',predecessor_manifest='mb',completed_steps=2,original_total_presentations=60),
              'q':dict(predecessor_execution_id='a',predecessor_manifest='ma',completed_steps=1,original_total_presentations=60,
                       version='accepted-partial-training-continuation/1',partial_receipt='partial',checkpoint_inventory='cp'),
              'partial':dict(completed_steps=1)}
        data=dict(entries={},entry_phases={'b':'pb'},phases={'pb':{'approval':{'planned_continuation':'q'}}})
        for k,ref in [('a',None),('b','q')]:
            docs['m'+k]=dict(execution_id=k,planned_continuation=ref,formal_conditions=[dict(resume_checkpoint_ref='cp')])
            docs['q' if k=='a' else 'p']['predecessor_manifest']={'sha256':k,'path':'m'+k}
            data['entries'][k]=dict(state='settled',accounting=dict(state='COMPLETED'),execution_manifest_sha256=k,
                                    proposal=dict(planned_continuation=ref))
        prefix='schema_study.execution.planned_continuation.'
        with patch(prefix+'validate',return_value=docs['p']),patch(prefix+'read_bound',side_effect=lambda r:docs[r if isinstance(r,str) else r['path']]):
            def verify(keys):
                validate_chain(data,{},dict(planned_continuation='p'),keys)
            verify(['a','b'])
            with self.assertRaises(ValueError):
                verify(['a','b','fork'])
            docs['partial']['completed_steps']=2
            with self.assertRaises(ValueError):
                verify(['a','b'])
