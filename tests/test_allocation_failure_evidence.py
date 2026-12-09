"""Synthetic CPU tests: evidence survives strict CUDA/hardware rejection."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from schema_study.execution.experiment_governance import validate_allocation_with_evidence
from schema_study.execution.resource_contract import ResourceError

class AllocationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.plan={'output_dir':str(self.root/'runs'/'evaluation')}
        self.diag={'cuda_init':{'success':True},'devices':[{'name':'synthetic-device','memory_mib':19968,'compute_capability':[8,0]}]}
        self.path=self.root/'runs/evaluation.preflight/allocation.PRIVATE.json'
    def tearDown(self):self.tmp.cleanup()
    def call(self):return validate_allocation_with_evidence(self.plan,{'JobId':'123'},self.diag,{},'a'*64,self.root/'runs')
    def test_hardware_failure_retains_identity_and_reraises(self):
        def reject(*args):
            self.assertEqual(json.loads(self.path.read_text())['hardware_acceptance'],'pending')
            raise ResourceError('GPU model mismatch')
        with patch('schema_study.execution.bp1_execution.allocation_check',side_effect=reject):
            with self.assertRaisesRegex(ResourceError,'GPU model mismatch'):self.call()
        d=json.loads(self.path.read_text());self.assertEqual(d['hardware_acceptance'],'rejected');self.assertEqual(d['diagnostics'],self.diag)
        self.assertFalse(Path(self.plan['output_dir']).exists())
    def test_cuda_failure_is_persisted_without_device_acceptance(self):
        self.diag['cuda_init']={'success':False,'message':'synthetic failure'}
        with patch('schema_study.execution.bp1_execution.allocation_check') as check:
            with self.assertRaisesRegex(ResourceError,'CUDA runtime unavailable'):self.call()
            check.assert_not_called()
        self.assertEqual(json.loads(self.path.read_text())['hardware_acceptance'],'rejected')
    def test_success_and_no_overwrite(self):
        with patch('schema_study.execution.bp1_execution.allocation_check') as check:
            self.assertEqual(self.call(),self.path.resolve());check.assert_called_once()
            with self.assertRaisesRegex(ResourceError,'Existing allocation evidence'):self.call()
        self.assertEqual(json.loads(self.path.read_text())['hardware_acceptance'],'accepted')
    def test_destination_escape_rejected(self):
        self.plan['output_dir']=str(self.root/'outside')
        with self.assertRaisesRegex(ResourceError,'outside approved'):self.call()
