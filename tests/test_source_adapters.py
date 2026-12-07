from schema_study.execution.validated_history import fingerprint as dependency_fingerprint
import tempfile,unittest
from pathlib import Path
from schema_study.semantics.source_adapters import *
class Tests(unittest.TestCase):
 def test_byte_invalidation(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x';p.write_text('a');h=dependency_fingerprint([p]);p.write_text('b');self.assertNotEqual(h,dependency_fingerprint([p]));p.unlink()
   self.assertEqual(dependency_fingerprint([p]),((str(p),None),))
 def test_no_symlink(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x';p.write_text('a');q=Path(d)/'q';q.symlink_to(p)
   with self.assertRaises(ValueError):dependency_fingerprint([q])
 def test_exact_alias_conversion(self):
  x=normalise_alias_container({'A':'Drug X'},{'A':['Drug X'],'B':['Gene Y']});self.assertEqual(x['aliases'],['A']);self.assertEqual(x['original'],{'A':'Drug X'})
 def test_alias_ambiguity_rejected(self):
  with self.assertRaises(ValueError):normalise_alias_container({'A':'different'},{'A':['Drug X']})
  with self.assertRaises(ValueError):normalise_alias_container(['A','A'],{'A':['Drug X']})
 def test_unsupported_component(self):
  with self.assertRaises(ValueError):validate_component('causal')
 def test_exact_offsets(self):
  self.assertEqual(exact_source_span('ABC',0,2,'AB')['end'],2)
  with self.assertRaises(ValueError):exact_source_span('ABC',0,2,'BC')
 def test_mask_only_verified_spans(self):
  r=mask_explicit_mentions('X inhibits Y.',[{'start':0,'end':1,'text':'X','alias':'A'},{'start':11,'end':12,'text':'Y','alias':'B'}]);self.assertEqual(r['masked_text'],'<ENTITY_A> inhibits <ENTITY_B>.')
  self.assertIsNone(mask_explicit_mentions('unknown',[])['masked_text'])
 def test_certainty_no_multisentence_aggregation(self):
  self.assertIsNone(certainty_link({'sentence_ids':[1,2]}, {})['score'])
 def test_certainty_identity(self):
  f={'sentence_ids':[1],'source_hash':'h','quotations':['X.']};v=certainty_link(f,{('h',1):{'quotation':'X.','score':3.5,'truncated':True}});self.assertTrue(v['truncated'])
 def test_unavailable_not_zero(self):
  r=nli_pair('', 'x','support_forward','s','p');self.assertIsNone(r['value']);self.assertEqual(r['status'],'unavailable')

 def test_saved_output_pipeline_preserves_unavailable(self):
  import json
  from test_source_indexed import IndexedSource
  from schema_study.semantics.integrated_semantics import prepare_indexed_source_measurement
  f=IndexedSource();f.setUp();atom=f.v['findings'][0]['atoms'][0];atom['entity_aliases']={'A':'A','B':'B'}
  result=prepare_indexed_source_measurement(f.q,json.dumps(f.v))
  row=result['measurement_rows'][0]
  self.assertTrue(row['atom']['alias_normalisation']['changed']);self.assertIsNone(row['completeness']['value']);self.assertEqual(row['masked']['status'],'unavailable');self.assertFalse(row['human_review_completed'])

 def test_unavailable_certainty_and_original_identity(self):
  f={'sentence_ids':[1],'source_hash':'h','quotations':['X.']}
  v=certainty_link(f,{('h',1):{'quotation':'X.','score':None,'truncated':False,'status':'unavailable'}})
  self.assertIsNone(v['score']);self.assertEqual(v['status'],'unavailable');self.assertEqual(v['source_hash'],'h')
  self.assertEqual(v['sentence_ids'],[1])

if __name__=='__main__':unittest.main()
