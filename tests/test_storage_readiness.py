from datetime import datetime,timezone,timedelta
import unittest
from schema_study.preservation.storage_readiness import preflight,identity,safe_concurrent_capacity,measured_size,scenarios


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,3,tzinfo=timezone.utc)
        self.q=dict(scope='user_work',captured_at=self.now.isoformat(),soft_bytes=10000,used_bytes=1000,in_doubt_bytes=1000,
                    soft_files=1000,used_files=100,in_doubt_files=100)
        self.w=dict(peak_bytes=1000,temporary_bytes=200,files=50,existing_liabilities_bytes=200,existing_liabilities_files=10,
                    training_conditions=1,publication_included=True)
        self.e=dict(approved=True,retention_and_packing_adopted=True,checkpoint_readback_accepted=True,measured_sizes=True,
                    max_bytes=5000,max_files=500,wave_sha256=identity(self.w))
    def run_check(self):return preflight(self.q,self.w,self.e,now=self.now)
    def test_fit_with_margin_and_in_doubt(self):
        r=self.run_check();self.assertTrue(r['ready']);self.assertEqual(r['required_peak_bytes'],1400);self.assertEqual(r['actual_user_remaining_bytes'],8000)
    def test_quota_not_filesystem_free(self):
        self.q['scope']='filesystem';self.assertIn('USER_QUOTA_UNAVAILABLE',self.run_check()['blockers'])
    def test_stale_snapshot(self):
        self.q['captured_at']=(self.now-timedelta(minutes=6)).isoformat();self.assertIn('QUOTA_SNAPSHOT_STALE',self.run_check()['blockers'])
    def test_byte_shortfall(self):
        self.q['soft_bytes']=2100;self.assertIn('INSUFFICIENT_USER_BYTES',self.run_check()['blockers'])
    def test_inode_shortfall(self):
        self.q['soft_files']=210;self.assertIn('INSUFFICIENT_USER_FILE_QUOTA',self.run_check()['blockers'])
    def test_policy_not_approved(self):
        self.e['approved']=False;self.assertFalse(self.run_check()['ready'])
    def test_missing_publication_headroom(self):
        self.w['temporary_bytes']=0;self.assertIn('CHECKPOINT_PUBLICATION_HEADROOM_MISSING',self.run_check()['blockers'])
    def test_pending_readback(self):
        self.e['checkpoint_readback_accepted']=False;self.assertFalse(self.run_check()['ready'])
    def test_missing_rdsf_allocation(self):
        self.w['requires_RDSF']=True;self.assertIn('RDSF_PROJECT_QUOTA_UNCONFIRMED',self.run_check()['blockers'])
    def test_failed_slots_exhausted(self):
        self.w['failed_slots_exhausted']=True;self.assertIn('FAILED_OUTPUT_RETENTION_SLOTS_EXHAUSTED',self.run_check()['blockers'])
    def test_wave_identity_and_envelope(self):
        self.w['existing_liabilities_bytes']=5000;r=self.run_check();self.assertIn('APPROVED_WAVE_BINDING_MISMATCH',r['blockers']);self.assertIn('APPROVED_STORAGE_ENVELOPE_EXCEEDED',r['blockers'])
    def test_physical_capacity_not_authorisation(self):
        x=safe_concurrent_capacity(self.q,permanent_future_bytes=1000,permanent_future_files=100,
              per_training_peak_bytes=1000,per_training_peak_files=100,maximum_conditions=48)
        self.assertEqual(x['storage_only_capacity'],5);self.assertEqual(x['authorised_training_capacity'],0)
    def test_unknown_sizes_need_explicit_envelope(self):
        self.e['measured_sizes']=False;self.assertFalse(self.run_check()['ready'])
        self.e['explicit_provisional_envelope_approved']=True;self.assertTrue(self.run_check()['ready'])
    def test_incomplete_measurement_not_used(self):
        with self.assertRaises(ValueError):measured_size({'measured':True},{'condition_id':'c','model_revision':'r'}, {})
    def test_wrong_measurement_environment_denied(self):
        r=dict(measured=True,condition_id='c',model_revision='r',configuration_sha256='cfg',environment_sha256='wrong',
               checkpoint_manifest_sha256='0'*64,final_model_bytes=100,resume_checkpoint_bytes=200,peak_temporary_bytes=200,file_count=5,allocated_bytes=200)
        with self.assertRaises(ValueError):measured_size(r,dict(condition_id='c',model_revision='r',configuration_sha256='cfg',environment_sha256='expected'),{})
    def test_scenarios_keep_complete_dynamic_matrix_and_headroom(self):
        matrix=[dict(condition_id=g+str(i),group=g,model_revision='r') for g in 'ABC' for i in range(2)]
        prior={'conditions':[dict(condition_id=c['condition_id'],trainable_parameters_estimate=1000,retained_checkpoints=100) for c in matrix if c['group']!='A']}
        x=scenarios(matrix,{'biored/test':3,'bc8/bc8':4,'biored/dev':2},prior)
        self.assertEqual(x['conditions'],6);self.assertEqual(x['training_conditions'],4)
        self.assertEqual(x['total_prediction_records'],50)
        a,b,c=x['scenarios'];self.assertGreater(a['required_working_bytes'],b['required_working_bytes'])
        self.assertGreater(c['required_RDSF_bytes'],c['RDSF_bytes']);self.assertGreater(c['temporary_checkpoint_publication_bytes'],0)


if __name__=='__main__':unittest.main()
