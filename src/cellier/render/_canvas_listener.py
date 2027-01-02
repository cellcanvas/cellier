"""What a canvas tells the view that draws on it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable


FrameState = Literal["changing", "settling", "settled"]
"""What the frame last drawn is.

``"changing"`` is the first frame after something changed, or any frame of a
view that does not average frames.  ``"settling"`` is the same picture again,
improving.  ``"settled"`` is the last of those: another frame would be the same.
"""


class CanvasListener(NamedTuple):
    """The calls a canvas makes to its ``CanvasView``.

    Each toolkit's canvas class has a ``listener`` and calls it from the
    toolkit's own methods.  It is `SILENT_LISTENER` until the view sets one,
    and again once the view is closed: a toolkit can keep a closed canvas
    alive, and a listener holds the view.

    Parameters
    ----------
    on_input : Callable[[dict], None]
        An input event arrived.  It is queued and not yet handled.
    on_resize : Callable[[int, int], None]
        The canvas has a new logical size, ``(width, height)``.
    on_connected : Callable[[], None]
        The front end showed that it is live.  May be called many times.
    frame_state : Callable[[], FrameState]
        What the frame last drawn is.  For a canvas on which a picture is
        slow to send, so that it can send fewer.
    """

    on_input: Callable[[dict], None]
    on_resize: Callable[[int, int], None]
    on_connected: Callable[[], None]
    frame_state: Callable[[], FrameState]


def _ignore(*_args: Any) -> None:
    """Do nothing."""


def _changing() -> FrameState:
    return "changing"


SILENT_LISTENER = CanvasListener(_ignore, _ignore, _ignore, _changing)
"""The listener of a canvas with no view; every call does nothing."""
