"""One POSIX record-lock protocol for all resource-ledger mutations.

The permanent sidecar inode must never be removed. POSIX locks are process
scoped, so threads also share a mutex; that mutex is not the cross-node lock.
No flock fallback is permitted. Failure or timeout always denies the operation.
"""
from contextlib import contextmanager
import errno
import fcntl
import os
from pathlib import Path
import stat
import threading
import time

from schema_study.execution.resource_contract import ResourceError, require

PROTOCOL = "posix-lockf-v1"
_mutexes = {}
_registry = threading.Lock()
_active = set()


def _after_fork():
    global _mutexes, _registry, _active
    _mutexes, _registry, _active = {}, threading.Lock(), set()


os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def ledger_lock(path, timeout=30):
    path = Path(path)
    key = str(path.absolute())
    with _registry:
        mutex = _mutexes.setdefault(key, threading.RLock())
    deadline = time.monotonic() + timeout
    require(mutex.acquire(timeout=timeout), "Ledger thread-lock timeout")
    fd = None
    entered = False
    try:
        require(key not in _active, "Nested ledger transactions are prohibited")
        _active.add(key)
        entered = True
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "Unsafe ledger lock inode")
        while True:
            try:
                fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise ResourceError("POSIX ledger locking unavailable") from exc
                require(time.monotonic() < deadline, "Ledger record-lock timeout")
                time.sleep(min(.05, max(0, deadline-time.monotonic())))
        current = path.lstat()
        require((st.st_dev, st.st_ino) == (current.st_dev, current.st_ino), "Ledger lock inode replaced")
        yield
    finally:
        if fd is not None:
            # Closing the sole sidecar descriptor releases the process record lock.
            os.close(fd)
        if entered:
            _active.remove(key)
        mutex.release()
