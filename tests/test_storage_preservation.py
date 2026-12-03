from pathlib import Path
import tempfile
import unittest
from schema_study.preservation.storage_preservation import inventory,verify_readback


class PreservationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.source=self.root/'source';self.source.mkdir()
        (self.source/'model').write_bytes(b'synthetic');(self.source/'metrics').write_bytes(b'{}')
        self.expected=inventory(self.source,['model','metrics'],'approved/RDSF/proposed-batch')
        self.receipt=dict(readback_source=self.expected['destination_root'],inventory_sha256=self.expected['inventory_sha256'],transfer_completed=True)
    def tearDown(self):self.tmp.cleanup()
    def test_exact_readback(self):
        r=verify_readback(self.expected,self.source,self.receipt);self.assertEqual(r['members_verified'],2);self.assertFalse(r['source_deletion_authorised'])
    def test_missing_or_extra_members(self):
        (self.source/'extra').write_text('x')
        with self.assertRaises(ValueError):verify_readback(self.expected,self.source,self.receipt)
        (self.source/'extra').unlink();(self.source/'model').unlink()
        with self.assertRaises(ValueError):verify_readback(self.expected,self.source,self.receipt)
    def test_corruption(self):
        (self.source/'model').write_bytes(b'changed')
        with self.assertRaises(ValueError):verify_readback(self.expected,self.source,self.receipt)
    def test_no_destination_receipt(self):
        self.receipt['transfer_completed']=False
        with self.assertRaises(ValueError):verify_readback(self.expected,self.source,self.receipt)


if __name__=='__main__':unittest.main()
