"""A callback that does not keep its owner alive.

An object that hands its own bound method to something it owns makes a
reference cycle, so it is freed when the garbage collector runs and not when it
is dropped.  Through a Qt wrapper the collector cannot see such a cycle, and it
is never freed.  `weak_callback` holds the method's instance weakly instead.
"""

from __future__ import annotations

import inspect
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


def weak_callback(fn: Callable | None, dead_result: Any = None) -> Callable | None:
    """*fn*, holding its instance weakly when it is a bound method.

    Parameters
    ----------
    fn : Callable or None
        The callback.  Anything but a bound method is returned unchanged.
    dead_result : Any
        What the callback returns once its instance has been collected.

    Returns
    -------
    callback : Callable or None
        Calls *fn* while its instance lives, and returns *dead_result* after.
    """
    if fn is None or not inspect.ismethod(fn):
        return fn
    ref = weakref.WeakMethod(fn)

    def call(*args: Any) -> Any:
        method = ref()
        return dead_result if method is None else method(*args)

    return call
