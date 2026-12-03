import json
from pathlib import Path
import tempfile
import unittest
from schema_study.preservation.checkpoint_retention import atomic,digest,identity
from schema_study.preservation.prediction_storage import pack_predictions,iter_packed
from schema_study.extraction_evaluation.joint_scoring import read_predictions


class PredictionStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name).resolve();self.source=self.root/'raw';self.source.mkdir()
        self.records=[dict(example_id=str(i),request_id=str(i),binding='condition',raw_output='line1\nline2',status='parse_error') for i in range(5)]
        files={}
        for row in self.records:
            p=self.source/(identity(row['example_id'])+'.json');atomic(p,row);files[p.name]=digest(p)
        snapshot=self.source/'prediction_snapshot.json';atomic(snapshot,dict(root=str(self.source),binding='condition',files=files))
        acceptance=self.root/'acceptance.json';atomic(acceptance,dict(status='ACCEPTED',binding='condition',expected_records=5,
            source_snapshot_ref=dict(path=str(snapshot),sha256=digest(snapshot))))
        self.ref=dict(path=str(acceptance),sha256=digest(acceptance));self.dest=self.root/'packed'
    def tearDown(self):self.tmp.cleanup()
    def test_exact_records_and_evaluation_adapter(self):
        pack_predictions(self.source,self.dest,self.ref,2)
        raw=list(read_predictions(self.source));packed=list(read_predictions(self.dest))
        self.assertEqual(raw,packed);self.assertEqual(len(packed),5);self.assertTrue(self.source.exists())
        self.assertEqual(len(list(self.dest.glob('*.records'))),3)
    def test_changed_source_denied(self):
        next(self.source.glob('0*.json'),next(self.source.glob('*.json'))).write_text('{}')
        with self.assertRaises(ValueError):pack_predictions(self.source,self.dest,self.ref,2)
        self.assertFalse(self.dest.exists())
    def test_corrupt_shard_denied(self):
        pack_predictions(self.source,self.dest,self.ref,2);next(self.dest.glob('*.records')).write_text('bad')
        with self.assertRaises(ValueError):list(iter_packed(self.dest))
    def test_partial_pack_denied(self):
        pack_predictions(self.source,self.dest,self.ref,2);(self.dest/'COMPLETE').unlink()
        with self.assertRaises((ValueError,FileNotFoundError)):list(iter_packed(self.dest))
    def test_duplicate_export_denied(self):
        pack_predictions(self.source,self.dest,self.ref,2)
        with self.assertRaises(ValueError):pack_predictions(self.source,self.dest,self.ref,2)
    def test_unaccepted_source_denied(self):
        p=Path(self.ref['path']);v=json.loads(p.read_text());v['status']='PENDING';atomic(p,v);self.ref['sha256']=digest(p)
        with self.assertRaises(ValueError):pack_predictions(self.source,self.dest,self.ref,2)


if __name__=='__main__':unittest.main()
