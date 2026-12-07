"""Disabled validation must never reach a resource mutation or scheduler call."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from schema_study.execution.efficiency_submission import submit
from schema_study.execution.efficiency_validation import validate_manifest
from schema_study.extraction.joint_extraction import _file_hash
from schema_study.execution.resource_contract import ResourceError
class BoundaryTests(unittest.TestCase):
 def test_disabled_submission_has_no_side_effects(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);panel=root/'panel.json';panel.write_text(json.dumps({'version':'paired-efficiency-panel/1','development':[{'example_id':str(i),'dataset':'biored','split':'dev'} for i in range(32)],'condition':{'granularity':'E2/P3'},'training':[{}]*32,'checkpoint_header':{'step':9750,'total_steps':11710},'limits':{'requests':132,'training_examples':80,'training_steps':5,'prefix_builds':0}}))
   plan={'contract':'bp1-execution/v1','efficiency_contract':'paired-efficiency-validation/1','benchmark':'encoder-rtx','resources':{'walltime_seconds':1200,'gpus':1,'nodes':1,'tasks':1,'cpus':4,'memory_mib':32768,'account':'sscm013902','partition':'gpu','qos':'normal','gres':'gpu:rtx_3090:1','min_gpu_memory_mib':23000},'automatic_retry':False,'publication_seconds':120,'panel':{'path':str(panel),'sha256':_file_hash(panel)},'modes':['original','schema','document','window4'],'executable':False}
   path=root/'disabled.json';path.write_text(json.dumps(plan))
   with patch('schema_study.execution.efficiency_submission.ResourceLedger') as ledger,patch('subprocess.run') as run:
    with self.assertRaisesRegex(ResourceError,'Disabled'):submit(path,root/'site.env')
    ledger.assert_not_called();run.assert_not_called()
   plan['resources']['min_gpu_memory_mib']=1
   with self.assertRaises(ResourceError):validate_manifest(plan)
if __name__=='__main__':unittest.main()
