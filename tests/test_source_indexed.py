import unittest,json,copy
from schema_study.semantics.source_indexed import PROTOCOL,INSTRUCTION,parse,validate_request
from schema_study.semantics.semantic_evaluation import stable_hash
class IndexedSource(unittest.TestCase):
 def setUp(self):
  source='A may not affect B.';content={'source':source,'entities':[{'role':'a','identity':'synthetic-a','mentions':[{'start':0,'end':1,'text':'A'}]},{'role':'b','identity':'synthetic-b','mentions':[{'start':17,'end':18,'text':'B'}]}],'sentences':[{'sentence_id':0,'start':0,'end':19,'quotation':source}]}
  # Fixture offsets are derived from the fixed original string, never fuzzy matched.
  content['entities'][1]['mentions'][0].update(start=source.index('B'),end=source.index('B')+1);content['sentences'][0]['end']=len(source)
  messages=[{'role':'system','content':INSTRUCTION},{'role':'user','content':json.dumps(content,sort_keys=True,ensure_ascii=False)}]
  self.q={'protocol':PROTOCOL,'content':content,'source_hash':stable_hash(source),'original_request_id':'fixed','cache_key':stable_hash([PROTOCOL['version'],'fixed']),'messages':messages,'prompt_hash':stable_hash(messages)}
  self.v={'status':'located','complete':True,'reason':'source','findings':[{'sentence_ids':[0],'atoms':[{'text':'A may not affect B.','component':'relation','entity_aliases':['A','B'],'sentence_ids':[0]}]}]}
 def test_exact_quotation_and_qualification_retained(self):
  d=parse(self.q,json.dumps(self.v));self.assertEqual(d['findings'][0]['quotations'],[self.q['content']['source']]);self.assertFalse(d['semantic_correctness_verified'])
 def test_reject_unknown_duplicate_and_boolean_ids(self):
  for ids in [[1],[0,0],[True],[]]:
   v=copy.deepcopy(self.v);v['findings'][0]['sentence_ids']=ids
   with self.assertRaises(ValueError):parse(self.q,json.dumps(v))
 def test_reject_foreign_alias_and_atom_evidence(self):
  for key,value in [('entity_aliases',['C']),('sentence_ids',[1]),('component','causal_truth')]:
   v=copy.deepcopy(self.v);v['findings'][0]['atoms'][0][key]=value
   with self.assertRaises(ValueError):parse(self.q,json.dumps(v))
 def test_truncation_never_accepted(self):self.assertEqual(parse(self.q,'{',False)['status'],'incomplete_output')
 def test_original_source_tamper_rejected(self):
  self.q['content']['source']+='x'
  with self.assertRaises(ValueError):validate_request(self.q)
