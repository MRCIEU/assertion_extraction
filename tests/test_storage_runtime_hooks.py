import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from schema_study import formal_tracks_v2 as tracks
from schema_study.preservation.checkpoint_retention import inspect,export_final,atomic,digest
from schema_study.execution.experiment_governance import verify_checkpoint_receipts
from schema_study.execution.resource_contract import ResourceError


class State:
    def state_dict(self):return {'synthetic_test_payload':1}


class TorchFixture:
    @staticmethod
    def save(value,path):Path(path).write_text(json.dumps(value))


class HookTests(unittest.TestCase):
    def test_formal_writer_publishes_complete_and_reader_verifies(self):
        with tempfile.TemporaryDirectory() as d:
            h=tracks.checkpoint_header('binding',1,0,16,10,'order')
            with patch.object(tracks,'_capture_rng',return_value={'synthetic_rng':1}):
                p=tracks._save_checkpoint(Path(d)/'checkpoints',h,State(),State(),State(),'C',TorchFixture)
            self.assertEqual(inspect(p)['header']['step'],1);tracks._verify_checkpoint(p)

    def test_final_inference_export_is_not_resume_state(self):
        with tempfile.TemporaryDirectory() as d:
            h=tracks.checkpoint_header('binding',1,0,16,10,'order')
            with patch.object(tracks,'_capture_rng',return_value={}):
                p=tracks._save_checkpoint(Path(d)/'checkpoints',h,State(),State(),State(),'C',TorchFixture)
            e=Path(d)/'selection.json';atomic(e,{'selection':'synthetic_fixture'})
            final=export_final(p,Path(d)/'final',[{'path':str(e),'sha256':digest(e)}]);tracks._verify_checkpoint(final)
            with self.assertRaisesRegex(ValueError,'no training recovery state'):
                tracks._load_checkpoint(final,'binding',10,'order',None,None,None,'C',None)

    def test_governance_final_manifest_and_readback_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);condition={'group':'C','condition_id':'synthetic-test','task_version':'test'};config={};data='data'
            binding=tracks.condition_identity(condition,config,data)
            h=tracks.checkpoint_header(binding,1,1,0,1,'order')
            with patch.object(tracks,'_capture_rng',return_value={}):
                p=tracks._save_checkpoint(root/'checkpoints',h,State(),State(),State(),'C',TorchFixture)
            e=root/'completion.json';atomic(e,{'status':'completed','binding':binding,'selected_checkpoint':str(p)})
            ref=lambda p:{'path':str(p),'sha256':digest(p)}
            final=export_final(p,root/'final',[ref(e)]);fref=ref(final/'FINAL_MODEL.json')
            a=root/'acceptance.json';atomic(a,dict(status='PASSED',synthetic=False,fresh_process=True,binding=binding,final_manifest_ref=fref))
            spec=dict(mode='evaluate',checkpoint=str(final),checkpoint_ref=fref,completion_ref=ref(e),final_acceptance_ref=ref(a),data_identity=data)
            verify_checkpoint_receipts(spec,condition,config)
            (final/'model.pt').write_text('changed synthetic fixture')
            with self.assertRaises((ValueError,ResourceError)):verify_checkpoint_receipts(spec,condition,config)


if __name__=='__main__':unittest.main()
