"""Prefix construction adds tokens without inventing another generation."""
import copy,tempfile,unittest
from pathlib import Path
from test_resource_accounting import fixture
from schema_study.execution.resource_contract import digest
from schema_study.execution.resource_workload import combine_manifests
class PrefixAccounting(unittest.TestCase):
 def test_exact_build_is_counted_once(self):
  with tempfile.TemporaryDirectory() as d:
   a,p,w,task,tokens=fixture(Path(d));task['units'][0]['exact_prefix_builds']=[{'input_sha256':'c'*64,'input_tokens':40,'count':1}];tokens['task_sha256']=digest(task)
   actual=combine_manifests(task,tokens);u=actual['units'][0]
   self.assertEqual(u['input_tokens'],140);self.assertEqual(u['requests'],1);self.assertEqual(u['output_tokens'],20)
   task['units'][0]['exact_prefix_builds'][0]['count']=2;tokens['task_sha256']=digest(task)
   with self.assertRaises(ValueError):combine_manifests(task,tokens)
if __name__=='__main__':unittest.main()
