import copy,json,unittest
from test_source_indexed import IndexedSource
from schema_study.semantics.source_explicit import PROTOCOL,INSTRUCTION,parse
from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.semantics.semantic_runtime import parse_semantic
class ExplicitSourceTests(unittest.TestCase):
 def setUp(self):
  f=IndexedSource();f.setUp();old=f.q
  old.update(source_version='synthetic',document_id='synthetic',candidate_id='synthetic',split='test')
  self.q={**copy.deepcopy(old),'original_request':old,'protocol':PROTOCOL,'messages':[{'role':'system','content':INSTRUCTION},old['messages'][1]],'cache_key':stable_hash([PROTOCOL['version'],old['cache_key']])};self.q['prompt_hash']=stable_hash(self.q['messages'])
  self.v=f.v;a=self.v['findings'][0]['atoms'][0];s=old['content']['sentences'][0];a.update(source_spans=[s],entity_mentions=[{'alias':'A','start':0,'end':1,'text':'A'}])
 def test_runtime_adapter_retains_raw_structural_acceptance(self):
  r=parse_semantic({'semantic_request':self.q,'method':'explicit_source'},json.dumps(self.v),True)
  self.assertEqual(r['status'],'located');self.assertFalse(r['semantic_correctness_verified'])
  self.assertIn('<ENTITY_A>',r['prediction']['findings'][0]['atoms'][0]['masked']['masked_text'])
 def test_bad_offset_alias_component_and_duplicate_evidence_rejected(self):
  for kind in ('offset','alias','component','duplicate'):
   v=copy.deepcopy(self.v);a=v['findings'][0]['atoms'][0]
   if kind=='offset':a['source_spans'][0]['start']=1
   elif kind=='alias':a['entity_aliases']={'A':'wrong'}
   elif kind=='component':a['component']='causation'
   else:a['source_spans']*=2
   r=parse_semantic({'semantic_request':self.q,'method':'explicit_source'},json.dumps(v),True)
   self.assertEqual(r['status'],'parse_or_source_validation_failure')
 def test_missing_mentions_stay_unavailable(self):
  self.v['findings'][0]['atoms'][0]['entity_mentions']=[]
  self.assertEqual(parse(self.q,json.dumps(self.v))['findings'][0]['atoms'][0]['masked']['status'],'unavailable')
 def test_frozen_source_and_incomplete_output(self):
  self.assertEqual(parse(self.q,'{',False)['status'],'incomplete_output')
  self.q['content']=copy.deepcopy(self.q['content']);self.q['content']['source']+='x'
  with self.assertRaises(ValueError):parse(self.q,json.dumps(self.v))
