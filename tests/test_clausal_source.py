import unittest,json,copy
from unittest.mock import patch
from schema_study.semantics.clausal_source import build_request,parse,validate_request,PROTOCOL
from schema_study.semantics.semantic_runtime import validate_request as runtime_validate,parse_semantic,runtime_row,PROTOCOLS
from schema_study.semantics.semantic_evaluation import stable_hash

class ClauseTests(unittest.TestCase):
 def setUp(self):
  self.source='Aspirin inhibits IL6 expression in cells.'
  self.q=build_request(source=self.source,entities=[{'role':'a','mentions':[{'start':0,'end':7,'text':'Aspirin'}]},{'role':'b','mentions':[{'start':17,'end':20,'text':'IL6'}]}],sentences=[{'sentence_id':0,'start':0,'end':len(self.source),'quotation':self.source}],focus_sentence_id=0,source_version='synthetic-fixture',document_id='synthetic',candidate_id='synthetic')
  self.atom={'component':'relation','subject':'Aspirin','predicate':'inhibits','complement':'IL6 expression in cells','sentence_ids':[0],'entity_aliases':['A','B'],'entity_references':[{'alias':'A','text':'Aspirin','occurrences':'unique'},{'alias':'B','text':'IL6','occurrences':'unique'}]}
  self.v={'status':'complete','complete':True,'atoms':[self.atom],'component_status':{'entity_category':'not_explicit','relation':'present','context':'not_explicit'},'reason':''}
 def run_parse(self):return parse(self.q,json.dumps(self.v))
 def test_complete_clause(self):
  x=self.run_parse();self.assertEqual(x['atoms'][0]['text'],self.source);self.assertEqual(x['atoms'][0]['masked']['masked_text'],'<ENTITY_A> inhibits <ENTITY_B> expression in cells.');self.assertFalse(x['semantic_correctness_verified']);self.assertEqual(x['source_atom_denominator'],1)
 def test_provenance(self):self.assertEqual(self.run_parse()['raw_response_sha256'],stable_hash(json.dumps(self.v)))
 def test_bare_fragment(self):
  self.v['atoms']=[{'text':'edema'}]
  with self.assertRaises(ValueError):self.run_parse()
 def test_fragment_predicate(self):
  self.atom['predicate']='inflammatory reaction'
  with self.assertRaises(ValueError):self.run_parse()
 def test_missing_complement(self):
  self.atom['complement']=''
  with self.assertRaises(ValueError):self.run_parse()
 def test_missing_subject(self):
  self.atom['subject']=''
  with self.assertRaises(ValueError):self.run_parse()
 def test_pronoun(self):
  self.atom['subject']='It'
  with self.assertRaises(ValueError):self.run_parse()
 def test_tautology(self):
  self.atom.update(predicate='is',complement='Aspirin')
  with self.assertRaises(ValueError):self.run_parse()
 def test_generated_offsets(self):
  self.atom['start']=0
  with self.assertRaises(ValueError):self.run_parse()
 def test_wrong_source(self):
  self.atom['sentence_ids']=[1]
  with self.assertRaises(ValueError):self.run_parse()
 def test_bad_component(self):
  self.atom['component']='biological_truth'
  with self.assertRaises(ValueError):self.run_parse()
 def test_component_missing(self):
  self.v['component_status']['relation']='not_explicit'
  with self.assertRaises(ValueError):self.run_parse()
 def test_forced_context(self):
  self.v['component_status']['context']='present'
  with self.assertRaises(ValueError):self.run_parse()
 def test_alias_omission(self):
  self.atom['entity_aliases']=['A'];self.atom['entity_references']=self.atom['entity_references'][:1]
  with self.assertRaises(ValueError):self.run_parse()
 def test_wrong_target(self):
  self.atom['entity_references'][1]['text']='IL8'
  with self.assertRaises(ValueError):self.run_parse()
 def test_duplicate_atom(self):
  self.v['atoms'].append(copy.deepcopy(self.atom))
  with self.assertRaises(ValueError):self.run_parse()
 def test_output_bound(self):
  self.v['atoms']=[copy.deepcopy(self.atom) for _ in range(9)]
  with self.assertRaises(ValueError):self.run_parse()
 def test_truncated(self):
  x=parse(self.q,json.dumps(self.v)[:-2],False);self.assertFalse(x['complete']);self.assertIsNone(x['source_atom_denominator']);self.assertEqual(x['atoms'],[])
 def test_malformed(self):
  with self.assertRaises(ValueError):parse(self.q,'{bad')
 def test_unavailable_preserved(self):
  self.v.update(status='unavailable',complete=False,atoms=[],reason='Cross-sentence evidence required',component_status={k:'unavailable' for k in self.v['component_status']});self.assertIsNone(self.run_parse()['source_atom_denominator'])
 def test_partial_not_promoted(self):
  self.v.update(status='unavailable',complete=False)
  with self.assertRaises(ValueError):self.run_parse()
 def test_repeated_reference(self):
  self.atom['complement']='IL6 and IL6 expression'
  with self.assertRaises(ValueError):self.run_parse()
 def test_all_occurrences(self):
  self.atom['complement']='IL6 and IL6 expression';self.atom['entity_references'][1]['occurrences']='all';self.assertEqual(len(self.run_parse()['atoms'][0]['entity_mentions']),3)
 def test_complete_source_identity(self):
  self.q['content']['source']+='!'
  with self.assertRaises(ValueError):validate_request(self.q)
 def test_runtime_registered(self):
  self.assertEqual(PROTOCOLS['clausal_source'],PROTOCOL);runtime_validate(self.q,'clausal_source');x=parse_semantic({'method':'clausal_source','semantic_request':self.q},json.dumps(self.v),True);self.assertEqual(x['status'],'structurally_ready_provisional');self.assertFalse(x['semantic_correctness_verified'])
 def test_runtime_failure_retained(self):
  self.v['atoms']=[{'text':'edema'}];x=parse_semantic({'method':'clausal_source','semantic_request':self.q},json.dumps(self.v),True);self.assertEqual(x['status'],'parse_or_source_validation_failure');self.assertIsNone(x['prediction'])
 def test_exact_tokens(self):
  self.q.update(input_tokens=2,input_ids_sha256=stable_hash([1,2]));mock={'input_ids':[1,2],'prompt_tokens':2,'rendered_prompt':'synthetic'}
  with patch('schema_study.extraction.prepared_qwen.render_tokens',return_value=mock):self.assertEqual(runtime_row(self.q,'clausal_source',None)['request_id'],self.q['cache_key'])
 def test_changed_tokens_rejected(self):
  self.q.update(input_tokens=2,input_ids_sha256=stable_hash([1,2]));mock={'input_ids':[1,3],'prompt_tokens':2,'rendered_prompt':'synthetic'}
  with patch('schema_study.extraction.prepared_qwen.render_tokens',return_value=mock):
   with self.assertRaises(ValueError):runtime_row(self.q,'clausal_source',None)
if __name__=='__main__':unittest.main()
