import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from schema_study.formal_axis_extension.event_state import Stage, stage, isolate, validate_takeover
from schema_study.execution.resource_contract import ResourceError
from schema_study.formal_axis_extension.events import dispatch, serial_event


class Evidence(TestCase):
    def test_accounting_lag(self):
        self.assertEqual(stage(scheduler='COMPLETED'), Stage.ACCOUNTING)
        self.assertEqual(stage(scheduler='FAILED'), Stage.ACCOUNTING)

    def test_receipt_lag(self):
        self.assertEqual(stage(scheduler='COMPLETED', settled=True), Stage.RECEIPT)

    def test_terminal_failure(self):
        self.assertEqual(stage(scheduler='FAILED', settled=True), Stage.FAILED)
        self.assertEqual(stage(scheduler='COMPLETED', settled=True, receipt='technical_failure'), Stage.FAILED)

    def test_pending(self):
        self.assertEqual(stage(), Stage.WAIT)
        self.assertEqual(stage(scheduler='PENDING'), Stage.QUEUE)
        self.assertEqual(stage(scheduler='RUNNING'), Stage.ACTIVE)

    def test_expired(self):
        self.assertEqual(stage(expired=True, permission=False), Stage.EXPIRED)
        self.assertEqual(stage(expired=True, intent=True), Stage.UNKNOWN)
        self.assertEqual(stage(authorised=False), Stage.LIMIT)

    def test_no_swallow(self):
        self.assertEqual(stage(healthy=False, intent=True), Stage.LEDGER)
        for ex in [ResourceError, RuntimeError]:
            with self.assertRaises(ex):
                isolate('unused', lambda: self.raise_error(ex), evidence={}, exceptions=(ValueError,))

    @staticmethod
    def raise_error(ex):
        raise ex('diagnostic')

    def test_permission_and_independent_success(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'held'
            self.assertIsNone(isolate(path, lambda: self.raise_error(PermissionError),
                                      state=Stage.PERMISSION, exceptions=(PermissionError,), evidence='old'))
            self.assertIn('PermissionError',json.loads(path.read_text())['traceback'])
            self.assertEqual(isolate(path, lambda: 'ok', evidence='new'), 'ok')

    def test_takeover(self):
        for previous, busy, replies in [('1',True,{'a':3}), ('2',False,{'a':3}),
                                         ('1',False,{}), ('1',False,{'a':'?'})]:
            with self.assertRaises(RuntimeError):
                validate_takeover(previous,'1',busy,['a'],replies)
        self.assertTrue(validate_takeover('1','1',False,['a'],{'a':'3'}))

    def test_crash(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(KeyboardInterrupt), serial_event(root):
                dispatch(root,'evaluate',{},lambda: self.raise_error(KeyboardInterrupt))
            with serial_event(root):
                self.assertEqual(dispatch(root,'evaluate',{},self.fail),'already recorded')
                self.assertRaises(RuntimeError,validate_takeover,'1','1',False,['evaluate'],{})
