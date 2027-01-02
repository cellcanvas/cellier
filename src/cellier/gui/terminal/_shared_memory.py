"""Shared memory that a terminal reads and removes.

Python's ``SharedMemory`` is not used: before 3.13 it always removes a block
when the process ends, and complains about one that the terminal has removed
already.

The terminal removes a block once it has read it, so at most a few exist at a
time.  After ``kill -9`` one may stay until the machine restarts, and macOS
cannot list them.  So the names are predictable, and each process keeps a
locked marker file.  A marker that can be locked belongs to a dead process: the
next start removes its blocks.
"""

from __future__ import annotations

import _posixshmem
import atexit
import contextlib
import fcntl
import mmap
import os
import tempfile
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

#: As many blocks as one process may have; a few are in use at a time.
SLOTS = 64

# One set per process: terminals see names, not who made them.
_marker: IO[str] | None = None  # kept open: the lock lasts as long as this process
_next = 0


def _folder() -> Path:
    return Path(tempfile.gettempdir()) / f"cellier-terminal-{os.getuid()}"


def remove(name: str) -> bool:
    """Remove the block *name*; return whether there was one."""
    try:
        _posixshmem.shm_unlink(f"/{name}")
    except FileNotFoundError:
        return False
    return True


def remove_left_over() -> int:
    """Remove what killed processes left; return how many blocks that were."""
    count = 0
    for path in _folder().glob("cel*"):
        try:
            with path.open("r+") as file:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                count += sum(remove(f"{path.name}_{i:x}") for i in range(SLOTS))
                path.unlink()
        except OSError:  # in use, or another start was faster
            continue
    return count


def _prefix() -> str:
    """Mark this process, once, and clean up after dead ones."""
    global _marker
    name = f"cel{os.getpid():x}"
    if _marker is None or Path(_marker.name).name != name:  # or forked
        folder = _folder()
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.stat().st_uid != os.getuid():
            raise PermissionError(f"{folder} belongs to another user.")
        remove_left_over()
        path = folder / name
        _marker = path.open("w")
        fcntl.flock(_marker, fcntl.LOCK_EX)
        atexit.register(path.unlink, missing_ok=True)
    return name


def create(size: int, fill: Callable[[mmap.mmap], None]) -> str:
    """Make a block of *size* bytes, let *fill* write it, and return its name.

    Whoever reads it removes it, or `remove` does.
    """
    global _next
    prefix = _prefix()
    for _ in range(SLOTS):
        _next = (_next + 1) % SLOTS
        name = f"{prefix}_{_next:x}"
        with contextlib.suppress(FileExistsError):
            fd = _posixshmem.shm_open(
                f"/{name}", os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600
            )
            try:
                os.ftruncate(fd, size)
                with mmap.mmap(fd, size) as block:
                    fill(block)
            except BaseException:
                remove(name)
                raise
            finally:
                os.close(fd)
            return name
    raise RuntimeError(f"The terminal has not read any of {SLOTS} pictures.")


def put_frame(frame: np.ndarray) -> str:
    """Put *frame*'s bytes in a new block and return its name."""

    def fill(block: mmap.mmap) -> None:
        target = np.ndarray(frame.shape, frame.dtype, buffer=block)
        target[:] = frame
        del target  # a buffer in use keeps the block from being closed

    return create(frame.nbytes, fill)
