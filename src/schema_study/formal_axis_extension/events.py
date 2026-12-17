"""Finite event handling. The ledger remains the sole reservation authority."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import tempfile

from schema_study.execution.ledger_lock import ledger_lock
from schema_study.execution.resource_contract import require


def publish(path, value, *, replace=False):
    """Publish complete bytes only. Immutable receipts must never be replaced."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    try:
        if replace:
            os.replace(f.name, path)
        else:
            os.link(f.name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(f.name).unlink(missing_ok=True)


@contextmanager
def serial_event(directory):
    """A separate POSIX lock serialises event handlers across CPU nodes."""
    with ledger_lock(Path(directory) / 'event.lock', timeout=600):
        yield


def dispatch(directory, key, payload, submit):
    """Called under serial_event. A lost scheduler response is never a retry."""
    directory = Path(directory)
    require(key.isascii() and key.replace('-', '').isalnum(), 'Invalid intent key')
    if (directory / 'STOP').exists():
        return 'paused'
    path = directory / 'intent' / key
    if path.exists():
        require(json.loads(path.read_text()) == payload, 'Changed operation')
        return 'already recorded'
    publish(path, payload)
    if (directory / 'STOP').exists():
        return 'held for review'
    job = str(submit())
    require(job.isascii() and job.isdigit(), 'Unconfirmed submission')
    publish(directory / 'responses' / key, dict(job_id=job))
    return job


def select(options, used, summary, campaign):
    """Pre-filter only. Recheck the canonical ledger atomically at release."""
    if summary['blocked']:
        return []
    require(len(set(used)) == len(used), 'Repeated logical unit')
    capacity = min(campaign['workers'] - campaign['open'],
                   campaign['project_workers'] - summary['open_allocations'])
    free = min(summary['remaining_gpu_seconds'], campaign['requested_left'],
               campaign['inflight_left'], campaign['actual_left'],
               campaign['project_inflight_left'])
    selected = []
    for uid, seconds, ready in options:
        if (ready is True and uid not in used and uid not in selected
                and 0 < seconds <= free and capacity > 0):
            selected.append(uid)
            free -= seconds
            capacity -= 1
    return selected
