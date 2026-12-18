"""Synthetic fixtures for a safe pause with a successful scheduler exit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from schema_study.design.joint_contract import identity
from schema_study.formal_axis_extension.evaluation_progress import encoder_split_review
from schema_study.preservation.checkpoint_retention import digest, atomic
from schema_study.preservation.prediction_storage import IncrementalPredictionStore, incremental_snapshot


class SplitReview(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.params = dict(binding='run', checkpoint='cp', condition_id='condition',
                           split='bc8', config_hash='config', data_identity='data')
        self.store = IncrementalPredictionStore(self.root, identity(['run', 'cp']))

    def prepare(self, ids=('a',), complete=False, status='valid_negative'):
        for key in ids:
            self.store.put(key, dict(condition_id='condition', split='bc8', dataset='bc8',
                                     configuration_sha256='config', data_identity='data',
                                     prediction=dict(relations=[]), status=status))
        snap = self.root / 'prediction_snapshot.json'
        atomic(snap, incremental_snapshot(self.root))
        receipt = dict(binding='run', scientific_result_accepted=False,
                       prediction_snapshot=dict(path=str(snap), sha256=digest(snap)),
                       status='paused_at_request_boundary')
        if complete:
            receipt.update(output=str(self.root), configuration_sha256='config', data_identity='data',
                           expected_examples=2, expected_ids_sha256=identity(['a', 'b']),
                           status='execution_completed_pending_scientific_acceptance')
        atomic(self.root / ('completion.json' if complete else 'continuation.json'), receipt)

    def review(self):
        return encoder_split_review(self.root, ['a', 'b'], **self.params)

    def test_pause_retains_prefix(self):
        self.prepare()
        result = self.review()
        self.assertEqual(result['pending_ids'], ['b'])
        self.assertFalse(result['executable'] or result['scientific_result_accepted'])
        with TemporaryDirectory() as tmp:
            dst = IncrementalPredictionStore(tmp, self.store.binding)
            dst.import_resume(result['resume'])
            self.assertTrue(dst.contains('a'))
            self.assertFalse(dst.contains('b'))

    def test_full_requires_scoring(self):
        self.prepare(['a','b'], True)
        r = self.review()
        self.assertEqual(r['remaining'], 0)
        self.assertFalse(r['scientific_result_accepted'])

    def test_gap(self):
        self.prepare(['b'])
        self.assertRaises(ValueError, self.review)

    def test_truncated_success(self):
        self.prepare(complete=True)
        self.assertRaises(ValueError, self.review)

    def test_ambiguous(self):
        self.prepare()
        atomic(self.root / 'completion.json', {})
        self.assertRaises(ValueError, self.review)

    def test_failed_record(self):
        self.prepare(status='runtime_failure')
        self.assertRaises(ValueError, self.review)

    def test_changed_manifest(self):
        self.prepare()
        atomic(self.root / 'prediction_snapshot.json', {})
        self.assertRaises(ValueError, self.review)

    def test_changed_checkpoint(self):
        self.prepare()
        self.params['checkpoint'] = 'foreign'
        self.assertRaises(ValueError, self.review)
    def test_replay_and_join(self):
        from schema_study.formal_axis_extension.evaluation_progress import verified_union
        self.prepare()
        original = self.review()
        self.assertEqual(original, self.review())
        self.assertRaises(ValueError,verified_union,['a','b'],[original])
        self.assertRaises(ValueError,verified_union,['a'],[original,original])
        self.root = self.root / 'second'
        self.store = IncrementalPredictionStore(self.root,identity(['run','cp']))
        self.prepare(['b'])
        second = encoder_split_review(self.root,['b','c'],**self.params)
        result = verified_union(['a','b'],[second, original])
        self.assertEqual([x['example_id'] for x in result],['a','b'])

    def test_noncontiguous(self):
        from schema_study.formal_axis_extension.evaluation_progress import split_review
        self.prepare(['b'])
        report = split_review(self.root,['a','b'],group='C',**self.params)
        self.assertEqual(report['state'],'noncontiguous_review_required')
        self.assertFalse(report['executable'])

    def test_invalid_qwen_is_not_pending(self):
        from schema_study.formal_axis_extension.evaluation_progress import split_review
        for group, point in [('A',None),('B','cp')]:
            dest = self.root / group
            store = IncrementalPredictionStore(dest,identity(['run',str(point)]))
            store.put('a',dict(condition_id='condition',split='bc8',dataset='bc8',
                                configuration_sha256='config',data_identity='data',status='parse_failure',
                                prediction=None,raw_output='invalid',generated_token_ids=[13],
                                input_sha256='a'*64,finish_reason='eos'))
            snap=dest/'prediction_snapshot.json'
            atomic(snap,incremental_snapshot(dest))
            atomic(dest/'continuation.json',dict(binding='run',scientific_result_accepted=False,
                   prediction_snapshot=dict(path=str(snap),sha256=digest(snap)),
                   status='paused_at_request_boundary'))
            report=split_review(dest,['a','b'],group=group,**dict(self.params,checkpoint=point))
            self.assertEqual((report['pending_ids'],report['retained_invalid']),(['b'],1))
            with self.assertRaises(ValueError):
                split_review(dest,['a','b'],group=group,**dict(self.params,checkpoint='different'))
