import copy,unittest
from test_formal_evaluation_v2 import schema,gold,perfect
from schema_study.analysis.predicate_axis import complete_axis
from schema_study.extraction_evaluation.joint_scoring import projection_maps,project_target
class Axis(unittest.TestCase):
 def fixture(self):
  s=schema();fine=gold();coarse=copy.deepcopy(fine)
  maps=projection_maps(s,'NATIVE','NATIVE','POLARITY','RELATED')
  for r in coarse:r['target']=project_target(r['target'],maps);r['condition_id']='coarse'
  return s,{'RELATED':{'gold':coarse,'training':coarse,'predictions':perfect(coarse)},'POLARITY':{'gold':fine,'training':fine,'predictions':perfect(fine)}}
 def test_complete_triangle_and_document_pairs(self):
  s,p=self.fixture();r=complete_axis(p,s,entity_level='NATIVE',levels=('RELATED','POLARITY'),replicates=20)
  self.assertEqual(sum(map(len,r['lower_triangular'].values())),3);self.assertEqual(len(r['paired_comparisons']),4)
  self.assertEqual(r['native']['RELATED']['detection_confusion']['tn'],1)
  self.assertTrue(all(x['statistics']['estimate']==0 for x in r['paired_comparisons']))
 def test_incomplete_condition_rejected(self):
  s,p=self.fixture();p['POLARITY']['predictions']=p['POLARITY']['predictions'][:1]
  with self.assertRaises(ValueError):complete_axis(p,s,entity_level='NATIVE',levels=('RELATED','POLARITY'),replicates=2)
 def test_invalid_prediction_not_repaired_by_projection(self):
  s,p=self.fixture();p['POLARITY']['predictions'][0]['prediction']['relations']=['unknown']
  r=complete_axis(p,s,entity_level='NATIVE',levels=('RELATED','POLARITY'),replicates=2)
  self.assertEqual(r['lower_triangular']['POLARITY']['RELATED']['coverage']['invalid'],1)
