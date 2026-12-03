"""Synthetic contract tests; no research records or model dependencies."""
import unittest
from schema_study.design.joint_contract import *

class ContractTest(unittest.TestCase):
    def test_order_and_overlap(self):
        a,b,swap=ordered_spans('abcdef',[(2,6)],[(0,4)])
        self.assertTrue(swap)
        self.assertEqual(mark_source('abcdef',a,b),'<<A>>ab<<B>>cd<</A>>ef<</B>>')
        with self.assertRaises(ValueError):ordered_spans('abc',[(0,2)],[(0,2)])
    def test_parser(self):
        good={'entity_a_type':'Entity','entity_b_type':'Entity','relations':[]}
        self.assertEqual(parse_output(canonical(good),['Entity'],['Any_Relation'])['status'],'valid_negative')
        for bad in ['```json\n{}\n```','{"x":1,"x":2}']:
            self.assertEqual(parse_output(bad,['Entity'],['Any_Relation'])['status'],'parse_failure')
        self.assertEqual(parse_output(canonical({**good,'entity_a_type':'X'}),['Entity'],['Any_Relation'])['status'],'invalid_label_or_shape')
        self.assertIsNone(parse_output(canonical(good),['Entity'],['Any_Relation'],complete=False)['prediction'])
    def test_shared_prefix_and_mask(self):
        vocab=[{'label':'Entity','definition':'Any given entity.'}]
        msgs=render_messages('<<A>>x<</A>> <<B>>y<</B>>',vocab,[{'label':'Any_Relation','definition':'Any positive relation.'}])
        req=request_record('PRIVATE','E0/P0',msgs,'schema','pop')
        self.assertNotIn('PRIVATE',canonical(msgs))
        target={'entity_a_type':'Entity','entity_b_type':'Entity','relations':[]}
        self.assertEqual(training_example(req,target,['Entity'],['Any_Relation'])['messages'][:2],msgs)
        self.assertEqual(assistant_labels([1,0,0],[1,1,0],[0,1,1]),[-100,0,-100])
    def test_assignment(self):
        ids=[str(x) for x in range(23)]; cond=['E0/P0','E1/P0','E2/P0']
        a=mixed_assignment(ids,cond);b=mixed_assignment(ids[::-1],cond[::-1])
        self.assertEqual(a,b)
        counts=Counter(a.values());self.assertLessEqual(max(counts.values())-min(counts.values()),1)
    def test_provenance_and_no_cross_prompt_reuse(self):
        msgs=render_messages('synthetic source',[{'label':'Entity','definition':'Generic entity.'}],[{'label':'R','definition':'Synthetic relation.'}])
        req=request_record('c','E0/P0',msgs,'schema','population')
        ref={k:req[k] for k in ('request_id','prompt_sha256','schema_id','population_id','condition')}
        execution={k:'synthetic' for k in EXECUTION_FIELDS};execution.update(learning_setting='zero_shot',adapter_sha256=None,seed=13)
        raw=canonical({'entity_a_type':'Entity','entity_b_type':'Entity','relations':[]})
        result=prediction_record(req,ref,raw,execution,['Entity'],['R'],execution_status='completed',complete=True,input_tokens=4,output_tokens=5)
        self.assertEqual(result['status'],'valid_negative')
        with self.assertRaises(ValueError):prediction_record(req,{**ref,'schema_id':'wrong'},raw,execution,['Entity'],['R'],execution_status='completed',complete=True,input_tokens=4,output_tokens=5)
        changed=prediction_record(req,ref,raw,{**execution,'decoding_sha256':'different'},['Entity'],['R'],execution_status='completed',complete=True,input_tokens=4,output_tokens=5)
        self.assertNotEqual(result['reuse_identity'],changed['reuse_identity'])
if __name__=='__main__':unittest.main()
