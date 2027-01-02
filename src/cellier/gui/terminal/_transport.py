"""How a picture travels to the terminal: in shared memory, or as text.

Shared memory needs a terminal on the same machine that can open it, and is
always exact.  Text works everywhere, over ssh too, and costs time to encode
and to send, so a picture that is about to change again is sent with few
colors.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

from cellier.gui.terminal._kitty import (
    Parts,
    encode_png,
    png_parts,
    shared_memory_parts,
)

if TYPE_CHECKING:
    from concurrent.futures import Executor

    import numpy as np


class Transport(Protocol):
    """Turns a frame into commands for the terminal.

    Parameters
    ----------
    name : str
        The name to ask for it by.
    lossy : bool
        Whether a frame can be sent quickly or exactly.  If not, every frame
        is exact.
    executor : Executor or None
        Where `pack` runs; ``None`` is the calling thread.
    """

    name: str
    lossy: bool
    executor: Executor | None

    def pack(
        self, frame: np.ndarray, *, exact: bool, holes: bool, quiet: bool
    ) -> tuple[Parts, str | None]:
        """Return the commands, and the shared memory block that they name."""
        ...


class SharedMemoryTransport:
    """The frame's bytes in shared memory, which the terminal removes."""

    name = "shared memory"
    lossy = False
    executor = None

    def pack(
        self, frame: np.ndarray, *, exact: bool, holes: bool, quiet: bool
    ) -> tuple[Parts, str | None]:
        from cellier.gui.terminal._shared_memory import put_frame

        height, width = frame.shape[:2]
        block = put_frame(frame)
        return shared_memory_parts(block, width, height), block


class TextTransport:
    """The frame as a PNG in the terminal's own output.

    Encoding takes 15 to 60 ms, so it has a thread of its own.  One thread for
    all canvases, because with two a picture could overtake an older one.
    """

    name = "text"
    lossy = True
    executor = ThreadPoolExecutor(1, "cellier-encode")

    def pack(
        self, frame: np.ndarray, *, exact: bool, holes: bool, quiet: bool
    ) -> tuple[Parts, str | None]:
        png = encode_png(frame, exact=exact, holes=holes)
        return png_parts(png, quiet=quiet), None
