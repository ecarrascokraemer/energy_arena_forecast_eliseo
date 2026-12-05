"""Cross-platform exclusive file locks (macOS / Linux: fcntl, Windows: msvcrt)."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _try_lock(handle) -> bool:
    try:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle) -> None:
    try:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def file_lock(path: Path, blocking: bool = True, poll: float = 0.5):
    """``with file_lock(p) as got:`` - ``got`` is False only if ``blocking=False``
    and another process holds the lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        got = _try_lock(handle)
        while blocking and not got:
            time.sleep(poll)
            got = _try_lock(handle)
        yield got
        if got:
            _unlock(handle)
    finally:
        handle.close()


def hold_nonblocking(path: Path):
    """Take the lock for the rest of the process; returns the open handle
    (keep a reference) or None if another process holds it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    if _try_lock(handle):
        return handle
    handle.close()
    return None
