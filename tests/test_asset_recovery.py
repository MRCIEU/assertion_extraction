"""Synthetic-only migrated archive safety regression tests."""
import copy,json,os,shutil,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from schema_study import asset_recovery as recovery
from synthetic_recovery_fixture import build

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic-stage2a-')
        self.root = Path(self.temp.name).resolve()
        self.m, self.i, self.l, self.b, self.d = build(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def plan(self):
        return recovery.plan_recovery(self.m, self.i, self.l, self.b, self.d)

    def test_dry_run_creates_nothing(self):
        plan = self.plan()
        self.assertTrue(plan['eligible_for_explicit_extraction'])
        self.assertFalse(plan['assets'][0]['archive_sha256_verified_now'])
        self.assertFalse(self.d.exists())

    def test_explicit_extraction_preserves_identity(self):
        result = recovery.execute_recovery(self.plan())
        self.assertEqual((self.d / 'storage/data/synthetic.txt').read_bytes(), b'SYNTHETIC fixture only. Not a research asset.\n')
        self.assertTrue(result['assets'][0]['archive_sha256_verified_now'])
        self.assertTrue(result['assets'][0]['member_checksum_matches_record'])

    def test_checksum_verification_without_extraction(self):
        plan = self.plan()
        recovery.verify_archives(plan)
        self.assertTrue(plan['assets'][0]['archive_sha256_verified_now'])
        self.assertFalse(self.d.exists())

    def test_no_overwrite_even_identical(self):
        recovery.execute_recovery(self.plan())
        plan = self.plan()
        self.assertFalse(plan['eligible_for_explicit_extraction'])
        with self.assertRaises(recovery.RecoveryError):
            recovery.execute_recovery(plan)

    def test_partial_archive_rejected(self):
        self.l['archives'][0]['status'] = 'partial'
        self.assertFalse(self.plan()['eligible_for_explicit_extraction'])

    def test_unvalidated_archive_rejected(self):
        self.l['archives'][0]['validation_status'] = 'unknown'
        self.assertFalse(self.plan()['eligible_for_explicit_extraction'])

    def test_unknown_archive_digest_unverifiable(self):
        self.l['archives'][0]['sha256'] = None
        self.assertIn('archive_checksum_unverifiable', self.plan()['assets'][0]['issues'])

    def test_ambiguous_member_not_selected(self):
        self.i['members'].append(dict(self.i['members'][0]))
        self.assertEqual(self.plan()['assets'][0]['status'], 'ambiguous')

    def test_missing_asset_reported(self):
        self.i['members'] = []
        self.assertEqual(self.plan()['assets'][0]['status'], 'missing')

    def test_optional_missing_does_not_substitute(self):
        self.m['assets'].append({'path': 'audits/missing.txt', 'required': False})
        result = recovery.execute_recovery(self.plan())
        self.assertEqual(result['assets'][1]['status'], 'missing')
        self.assertFalse((self.d / 'audits/missing.txt').exists())

    def test_unknown_metadata_schema_rejected(self):
        self.i['schema_version'] = 'unknown'
        with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_unreviewed_normalization_rejected(self):
        self.i['mapping_reviewed'] = False
        with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_synthetic_index_cannot_satisfy_research_manifest(self):
        self.m['synthetic'] = False
        with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_changed_original_metadata_rejected(self):
        (self.b / self.i['source_metadata'][0]['path']).write_text('SYNTHETIC changed')
        with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_archive_digest_mismatch_before_publication(self):
        self.l['archives'][0]['sha256'] = '0' * 64
        with self.assertRaises(recovery.RecoveryError): recovery.execute_recovery(self.plan())
        self.assertFalse(self.d.exists())

    def test_member_digest_mismatch_before_publication(self):
        self.m['assets'][0]['sha256'] = self.i['members'][0]['sha256'] = '0' * 64
        with self.assertRaises(recovery.RecoveryError): recovery.execute_recovery(self.plan())
        self.assertFalse((self.d / 'storage/data/synthetic.txt').exists())

    def test_member_size_mismatch(self):
        self.i['members'][0]['size'] += 1
        with self.assertRaises(recovery.RecoveryError): recovery.execute_recovery(self.plan())

    def test_indexed_missing_member(self):
        self.i['members'][0]['member'] = 'storage/data/absent.txt'
        with self.assertRaises(recovery.RecoveryError): recovery.execute_recovery(self.plan())

    def test_unsafe_index_paths(self):
        for path in ('/absolute', '../escape', 'a/../b', 'a\\b', 'C:drive', 'a//b', 'a\nb'):
            with self.subTest(path=path):
                self.i['members'][0]['member'] = path
                with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_symlink_destination_parent(self):
        self.d.mkdir()
        (self.d / 'storage').symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_protected_destinations(self):
        for dest in (self.b / 'restored', self.root, self.root / 'protected' / 'new'):
            with self.subTest(dest=dest):
                with self.assertRaises(recovery.RecoveryError):
                    recovery.plan_recovery(self.m, self.i, self.l, self.b, dest, protected_roots=[self.root / "protected"])

    def test_symlink_archive(self):
        archive = self.b / 'archives/synthetic.tar'
        original = self.b / 'archives/real.tar'
        archive.rename(original)
        archive.symlink_to(original)
        with self.assertRaises(recovery.RecoveryError): self.plan()

    def test_tar_links_devices_duplicates_rejected(self):
        for kind, duplicate in [('symlink', False), ('hardlink', False), ('device', False), ('file', True)]:
            with self.subTest(kind=kind, duplicate=duplicate):
                root = self.root / (kind + str(duplicate))
                args = build(root, kind=kind, duplicate=duplicate)
                with self.assertRaises(recovery.RecoveryError):
                    recovery.execute_recovery(recovery.plan_recovery(*args))
                self.assertFalse((args[-1] / 'storage/data/synthetic.txt').exists())

    def test_unsafe_actual_tar_member_rejected(self):
        args = build(self.root / 'traversal', member='../outside')
        # An index that misdescribes a tar member must not make it safe.
        args[1]['members'][0]['member'] = 'storage/data/synthetic.txt'
        with self.assertRaises(recovery.RecoveryError):
            recovery.execute_recovery(recovery.plan_recovery(*args))

    @unittest.skipUnless(shutil.which('zstd'), 'zstd unavailable; real tar.zst stream test not executed')
    def test_zstd_selected_archive(self):
        original = self.b / 'archives/synthetic.tar'
        compressed = self.b / 'archives/synthetic.tar.zst'
        subprocess.run(['zstd', '-q', '-o', str(compressed), str(original)], check=True)
        self.i['members'][0]['archive'] = 'archives/synthetic.tar.zst'
        self.l['archives'][0].update(archive='archives/synthetic.tar.zst', sha256=recovery.sha256(compressed))
        recovery.execute_recovery(self.plan())
        self.assertTrue((self.d / 'storage/data/synthetic.txt').is_file())

    def test_unavailable_zstd_is_explicit(self):
        with patch.object(recovery.shutil, 'which', return_value=None):
            with self.assertRaisesRegex(recovery.RecoveryError, 'requires an existing zstd'):
                with recovery.open_tar(self.b / 'archives/synthetic.tar.zst'):
                    pass
