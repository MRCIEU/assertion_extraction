"""Use the existing compact parser and synthetic source fixture."""
import json
import unittest

from schema_study.source_grounded.receipts import audit_one
from schema_study.semantics.semantic_evaluation import stable_hash


class Receipts(unittest.TestCase):
    def setUp(self):
        from test_deterministic_source import DeterministicSource
        f=DeterministicSource()
        f.setUp()
        q=self.q=f.q
        q.update(input_ids_sha256=stable_hash([3]),input_tokens=1)
        self.output=dict(request_id=q['cache_key'],status='ok',token_ids_sha256=q['input_ids_sha256'],
                         source_hash=q['source_hash'],protocol_hash=stable_hash(q['protocol']),
                         prompt_hash=q['prompt_hash'],method='deterministic_source',
                         synthetic=False,raw=json.dumps(f.v),generated_ids=[1,2],finish_reason='eos')
        self.clock=dict(request_id=q['cache_key'],input_tokens=1,output_tokens=2,
                        elapsed_seconds=0.5,finish_reason='eos')

    def test_recovery(self):
        result=audit_one(self.q,self.output,self.clock,{})
        self.assertTrue(result['structurally_complete'])
        self.assertEqual(result['mask_valid'],1)
        self.assertFalse(result['eligible_for_final_measurement'])
        self.assertIsNone(result['scientific_fidelity'])

    def test_identity(self):
        with self.assertRaises(ValueError):
            audit_one(self.q,dict(self.output,prompt_hash='foreign'),self.clock,{})

    def test_truncated(self):
        result=audit_one(self.q,dict(self.output,raw='{',finish_reason='length'),
                         dict(self.clock,finish_reason='length'),{})
        self.assertEqual(result['status'],'incomplete_output')
        self.assertFalse(result['structurally_complete'])

    def test_missing(self):
        result=audit_one(self.q,dict(request_id=self.q['cache_key'],status='missing_prediction'),None,{})
        self.assertIsNone(result['raw'])

    def test_timing(self):
        with self.assertRaises(ValueError):
            audit_one(self.q,self.output,dict(self.clock,output_tokens=3),{})

    def linked(self):
        from schema_study.source_grounded.pilot import CONDITIONS
        from schema_study.semantics.deterministic_source import process
        self.q.update(candidate_id='example',document_id='doc')
        parsed=process(self.q,self.output['raw'])
        proof=audit_one(self.q,self.output,self.clock,{})
        decision=dict(accepted=True,reviewer='fixture',request_hash=stable_hash(self.q),
                      raw_sha256=proof['raw_sha256'],denominator_hash=stable_hash(parsed['findings']))
        named='A may not affect B.'
        masked='Entity A may not affect Entity B.'
        view=dict(propositions=[dict(component='relation',text=named,atom_id='x')],
                  named=dict(status='verbalised',text=named),
                  masked=dict(status='verbalised',text=masked,category_statements=[],relations=[dict(text=masked)]))
        detected={k:dict(detected=k!='C.P0') for k in CONDITIONS}
        views={k:view if v['detected'] else None for k,v in detected.items()}
        row=dict(source_key=self.q['cache_key'],candidate_id='example',document_id='doc',dataset='bc8',
                 sampling=dict(sampling_weight=3),views=views,links=dict(outcomes=detected))
        sentences=[dict(sentence=dict(text=named,char_start=0,char_end=len(named)),certainty=None,
                        occurrences=[dict(document_id='doc')])]
        return [row,self.q,proof,decision,sentences,{}]

    def test_six_condition_link(self):
        from schema_study.source_grounded.linkage import assess
        r=assess(*self.linked())
        self.assertEqual(len(r['coverage_rows']),6)
        self.assertEqual(len(r['rows']),20)
        self.assertLessEqual(len(r['unique']),4)
        self.assertEqual(sum(x['unknown']==1 for x in r['coverage_rows']),5)
        self.assertEqual(sum(x['status']=='miss' for x in r['coverage_rows']),1)
        self.assertEqual(len(r['sentence_links']),1)

    def test_review_drift(self):
        from schema_study.source_grounded.linkage import assess
        for field,value in [('accepted',False),('denominator_hash','other'),('reviewer','')]:
            args=self.linked()
            args[3][field]=value
            with self.assertRaises(ValueError):
                assess(*args)

    def test_wrong_source_link(self):
        from schema_study.source_grounded.linkage import assess
        args=self.linked()
        args[4][0]['occurrences'][0]['document_id']='foreign'
        with self.assertRaises(ValueError):
            assess(*args)
