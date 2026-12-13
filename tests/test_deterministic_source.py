import copy,json,unittest
from test_source_indexed import IndexedSource
from test_explicit_source import ExplicitSourceTests
from schema_study.semantics.deterministic_source import request,process,exact_quotation,resolve_mentions
from schema_study.semantics.integrated_semantics import prepare_deterministic_source_measurement
from schema_study.semantics.semantic_evaluation import stable_hash

class DeterministicSource(unittest.TestCase):
 def setUp(self):
  f=IndexedSource();f.setUp();self.q=request(f.q);self.v=copy.deepcopy(f.v)
  self.atom=self.v['findings'][0]['atoms'][0];self.atom['entity_references']=[{'alias':x,'text':x,'occurrences':'unique'} for x in ('A','B')]
 def run_case(self,**kw):return process(self.q,json.dumps(self.v),**kw)
 def test_exact_source_entity_and_provenance(self):
  raw=json.dumps(self.v);r=prepare_deterministic_source_measurement(self.q,raw)
  self.assertEqual(r['source']['status'],'located');a=r['measurement_rows'][0];self.assertEqual(a['masked']['masked_text'],'<ENTITY_A> may not affect <ENTITY_B>.');self.assertFalse(a['semantic_correctness_verified']);self.assertIsNone(a['completeness']['value']);self.assertEqual(r['source']['raw_response_sha256'],stable_hash(raw))
 def test_all_components_preserved(self):
  for kind in ('entity_category','relation','context'):
   self.atom['component']=kind;self.assertEqual(self.run_case()['findings'][0]['atoms'][0]['component'],kind)
 def test_invalid_sentence_ids(self):
  for ids in ([9],[0,0],[True],[]):
   self.v['findings'][0]['sentence_ids']=ids
   with self.assertRaises(ValueError):self.run_case()
 def test_repeated_and_missing_quotations(self):
  s={'sentence_id':1,'start':5,'quotation':'abc abc'}
  self.assertEqual(exact_quotation(s,'abc')['reason'],'multiple_correspondences');self.assertEqual(exact_quotation(s,'absent')['reason'],'missing_correspondence');self.assertEqual(exact_quotation(s,'abc abc')['end'],12)
 def test_missing_source_identity(self):
  self.q['content']['source']=''
  with self.assertRaises(ValueError):self.run_case()
 def test_ambiguous_atom_mentions(self):
  self.atom['text']='A affects B and A.'
  r=self.run_case();a=r['findings'][0]['atoms'][0];self.assertEqual(a['masked']['status'],'unavailable');self.assertEqual(r['unavailable_atoms'],1)
 def test_explicit_all_occurrences(self):
  self.atom['text']='A affects B and A.';self.atom['entity_references'][0]['occurrences']='all';a=self.run_case()['findings'][0]['atoms'][0]
  self.assertEqual(len(a['entity_resolution']['verified_mentions']),3);self.assertEqual(a['masked']['masked_text'].count('<ENTITY_A>'),2)
 def test_unsupported_entity_and_no_fuzzy_matching(self):
  self.atom['entity_references'][0]['text']='a';r=self.run_case();self.assertEqual(r['status'],'structurally_recovered_with_unavailable')
 def test_substring_not_entity(self):
  self.atom['text']='Another effect on B.';r=self.run_case();self.assertEqual(r['unavailable_atoms'],1)
 def test_truncated_and_malformed_preserved(self):
  for raw,complete,status in [('{',False,'incomplete_output'),('{',True,'malformed_output')]:
   r=process(self.q,raw,complete);self.assertEqual(r['status'],status);self.assertEqual(r['findings'],[])
 def test_certainty_exact_single_sentence(self):
  lookup={(self.q['source_hash'],0):{'quotation':self.q['content']['source'],'score':.4,'truncated':False}}
  r=self.run_case(certainty=lookup);self.assertEqual(r['findings'][0]['certainty']['score'],.4)
  lookup[(self.q['source_hash'],0)]['quotation']='wrong';self.assertEqual(self.run_case(certainty=lookup)['findings'][0]['certainty']['status'],'unavailable')
 def test_saved_explicit_offsets_recovered_without_raw_edit(self):
  old=ExplicitSourceTests();old.setUp();old.v=copy.deepcopy(old.v);a=old.v['findings'][0]['atoms'][0];a['entity_mentions']=[{'alias':'A','start':999,'end':1000,'text':'A'},{'alias':'B','start':999,'end':1000,'text':'B'}];a['source_spans'][0]['start']=999
  raw=json.dumps(old.v);r=process(old.q,raw,legacy=True);self.assertEqual(r['status'],'located');self.assertTrue(r['raw_response_unchanged']);self.assertEqual(r['raw_response_sha256'],stable_hash(raw));self.assertEqual(a['entity_mentions'][0]['start'],999)
 def test_legacy_missing_quotation_not_replaced_by_sentence(self):
  old=ExplicitSourceTests();old.setUp();old.v=copy.deepcopy(old.v);old.v['findings'][0]['atoms'][0]['source_spans'][0]['quotation']='invented'
  r=process(old.q,json.dumps(old.v),legacy=True);a=r['findings'][0]['atoms'][0];self.assertFalse(a['source_available']);self.assertEqual(a['source_spans'],[]);self.assertEqual(a['masked']['status'],'unavailable')

 def test_legacy_outside_finding_atom_preserved_unavailable(self):
  old=ExplicitSourceTests();old.setUp();old.v=copy.deepcopy(old.v)
  a=copy.deepcopy(old.v['findings'][0]['atoms'][0]);a['sentence_ids']=[999];old.v['findings'][0]['atoms'].append(a)
  r=process(old.q,json.dumps(old.v),legacy=True)
  self.assertEqual(len(r['findings'][0]['atoms']),1);self.assertEqual(r['generated_atoms'],2)
  self.assertEqual(r['unavailable_original_atoms'][0]['original_atom'],a)
  self.assertEqual(r['status'],'structurally_recovered_with_unavailable')
