import copy,json,tempfile,unittest
from pathlib import Path
from schema_study.execution.research_purpose_authority import authority_root,validate_authority
from schema_study.execution.experiment_governance import file_hash
from schema_study.execution.resource_contract import digest

class PurposeRenewal(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
  self.old={'work_package_id':'synthetic','valid_until':'2030-01-02T00:00:00+00:00','purpose_ceilings':{'p':100},'maximum_requested_gpu_seconds_by_purpose':{'p':100}}
  self.parent=self.save('old',self.old);self.proof={'approved':True,'institutional_permission':True,'parent_authority':self.parent,'work_package_id':'synthetic','previous_valid_until':self.old['valid_until'],'valid_until':'2030-01-04T00:00:00+00:00'}
 def tearDown(self):self.tmp.cleanup()
 def save(self,n,x):
  p=self.root/n;p.write_text(json.dumps(x));return {'path':str(p),'sha256':file_hash(p)}
 def current(self,**changes):return self.save('new',{**self.old,'valid_until':self.proof['valid_until'],'parent_authority':self.parent,'renewal':self.save('proof',self.proof),**changes})
 def test_expiry_only_root_retained(self):self.assertEqual(authority_root(self.current()),self.parent)
 def test_cannot_enlarge_budget_or_reset_requested_cap(self):
  for k in ('purpose_ceilings','maximum_requested_gpu_seconds_by_purpose'):
   with self.assertRaisesRegex(ValueError,'scope'):authority_root(self.current(**{k:{'p':101}}))
 def test_missing_institutional_permission(self):
  self.proof['institutional_permission']=False
  with self.assertRaisesRegex(ValueError,'permission'):authority_root(self.current())
 def test_wrong_parent_or_expiry(self):
  self.proof['previous_valid_until']='2030-01-01T00:00:00+00:00'
  with self.assertRaises(ValueError):authority_root(self.current())
