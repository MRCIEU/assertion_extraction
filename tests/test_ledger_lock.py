"""Model-free record-lock safety and execution-grant regressions."""
import copy
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from schema_study.execution.ledger_lock import ledger_lock
from schema_study.execution.resource_contract import ResourceError, digest, validate_profile
from schema_study.execution.resource_ledger import ResourceLedger
from test_resource_accounting import fixture, proposal, snapshot, queue_row, CREATED, NOW


def hold_lock(path, ready):
    with ledger_lock(path):
        ready.set()
        time.sleep(30)


class LockTests(unittest.TestCase):
    def test_threads_and_aliases_serialize(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.lock'; events=[]
            def run():
                with ledger_lock(path):
                    events.append('enter');time.sleep(.01);events.append('exit')
            ts=[threading.Thread(target=run) for _ in range(4)]
            for t in ts:t.start()
            for t in ts:t.join()
            self.assertEqual(events,['enter','exit']*4)

    def test_timeout_and_killed_holder_release(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.lock';ctx=multiprocessing.get_context('spawn');ready=ctx.Event()
            p=ctx.Process(target=hold_lock,args=(path,ready));p.start()
            try:
                self.assertTrue(ready.wait(10))
                with self.assertRaisesRegex(ResourceError,'timeout'):
                    with ledger_lock(path,timeout=.1):pass
            finally:p.kill();p.join(5)
            with ledger_lock(path,timeout=1):pass

    def test_nested_call_does_not_drop_outer_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.lock'
            with ledger_lock(path):
                with self.assertRaisesRegex(ResourceError,'Nested'):
                    with ledger_lock(path):pass
            with ledger_lock(path):pass

    def test_symlink_lock_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'target';target.touch();path=Path(d)/'ledger.lock';path.symlink_to(target)
            with self.assertRaises(OSError):
                with ledger_lock(path):pass

    def test_protocol_and_directory_are_bound(self):
        with tempfile.TemporaryDirectory() as d:
            a,p,*_=fixture(Path(d))
            for value in ({},dict(p['ledger_locking'],protocol='flock'),dict(p['ledger_locking'],directory='/wrong')):
                other=dict(p,ledger_locking=value);a['scheduler']['profile_sha256']=digest(other)
                with self.assertRaises(ResourceError):validate_profile(a,other)

    def test_old_ledger_rejected_without_migration(self):
        with tempfile.TemporaryDirectory() as d:
            a,p,w,*_=fixture(Path(d));l=ResourceLedger(a['ledger_path'],a,p,w);l.initialize(now=CREATED)
            path=Path(a['ledger_path']);state=json.loads(path.read_text());state['version']='resource-ledger-v1';path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ResourceError,'migration'):l.summary()

    def test_short_manifest_grant_expires_before_approval(self):
        from test_resource_accounting import LedgerTests
        case=LedgerTests();case.setUp()
        try:
            token=case.reserve();case.bind_manifest(token)
            # Rebind an otherwise identical manifest in a fresh synthetic reservation.
            with case.ledger._locked():
                data=case.ledger._load();data['entries'][case.p['execution_id']]['execution_expires_at']='2030-01-01T11:59:59+00:00';case.ledger._save(data)
            case.ledger.begin_submission(case.p['execution_id'],snapshot(),now=NOW)
            with self.assertRaisesRegex(ResourceError,'expired'):
                with case.ledger.claim_existing_reservation(case.p['execution_id'],case.manifest_hash,'123',snapshot(queue=[queue_row(token,'RUNNING')]),now=NOW):pass
        finally:case.tearDown()
