"""What a canvas tells the view that draws on it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable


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
    """

    on_input: Callable[[dict], None]
    on_resize: Callable[[int, int], None]
    on_connected: Callable[[], None]


def _ignore(*_args: Any) -> None:
    """Do nothing."""


SILENT_LISTENER = CanvasListener(_ignore, _ignore, _ignore)
"""The listener of a canvas with no view; every call does nothing."""
