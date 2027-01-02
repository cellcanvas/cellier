"""A notebook viewer runs on one thread, whatever thread its host calls it from.

``marimo run`` has one kernel thread per page in one process; JupyterLab
delivers widget messages on an ipykernel subshell thread.  Both are stood in
for here by plain threads with an asyncio loop each, so no browser is needed.
"""

from __future__ import annotations

import asyncio
import importlib
import pkgutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pygfx as gfx
import pytest

pytest.importorskip("rendercanvas.anywidget")

import anywidget
import traitlets
from rendercanvas.anywidget import AnywidgetRenderCanvas

import cellier.gui.anywidget
from cellier.gui.anywidget._loop import (
    CellierAnyWidget,
    LoopOwned,
    canvas_group,
)
from cellier.render.canvas_view import CanvasView

TIMEOUT_S = 30.0


class KernelThread:
    """A thread running one asyncio loop: one page of ``marimo run``, or a subshell."""

    def __init__(self, name: str) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._end: asyncio.Event | None = None
        self.thread = threading.Thread(target=self._main, name=name, daemon=True)
        self.thread.start()
        assert self._ready.wait(TIMEOUT_S)

    def _main(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._end = asyncio.Event()
        self._ready.set()
        await self._end.wait()

    def call(self, fn, *args):
        """Run ``fn`` on this thread, inside its loop, and return its result."""

        async def _run():
            return fn(*args)

        return asyncio.run_coroutine_threadsafe(_run(), self.loop).result(TIMEOUT_S)

    def flush(self) -> None:
        """Wait until every callback already queued on this loop has run."""
        self.call(lambda: None)

    def end(self) -> None:
        """End the loop, as a kernel does when its session expires."""
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self._end.set)
            self.thread.join(TIMEOUT_S)
            assert not self.thread.is_alive()


@pytest.fixture
def kernels():
    made = [KernelThread("kernel-a"), KernelThread("kernel-b")]
    yield made
    for kernel in made:
        kernel.end()


def _make_view() -> CanvasView:
    scene = gfx.Scene()
    return CanvasView(
        uuid4(), uuid4(), get_scene_fn=lambda _sid: scene, dim="2d", gui="anywidget"
    )


def _record_ticks(canvas) -> list[str]:
    """Record the thread of each draw the canvas's scheduler task asks for."""
    ticks: list[str] = []

    def _request_draw() -> None:
        ticks.append(threading.current_thread().name)
        # No frame is drawn, so release the scheduler task for its next tick.
        canvas._BaseRenderCanvas__scheduler.on_cancel_draw()

    canvas._rc_request_draw = _request_draw
    return ticks


def _wait_for(condition) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _update(**state) -> dict:
    return {"content": {"data": {"method": "update", "state": state}}, "buffers": []}


class _Probe(CellierAnyWidget):
    _esm = "export default {}"
    value = traitlets.Int(0).tag(sync=True)

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[int, str]] = []
        self.observe(self._on_value, names="value")

    def _on_value(self, change) -> None:
        self.seen.append((change["new"], threading.current_thread().name))


# -- canvases ---------------------------------------------------------------


def test_each_kernel_draws_on_its_own_thread(kernels):
    views = [kernel.call(_make_view) for kernel in kernels]
    ticks = [
        kernel.call(_record_ticks, view.widget)
        for kernel, view in zip(kernels, views, strict=True)
    ]

    for recorded in ticks:
        _wait_for(lambda recorded=recorded: len(recorded) >= 3)

    assert set(ticks[0]) == {"kernel-a"}
    assert set(ticks[1]) == {"kernel-b"}
    for kernel, view in zip(kernels, views, strict=True):
        kernel.call(view.close)


def test_a_session_that_ends_leaves_the_other_canvas_open(kernels):
    first, second = kernels
    view_a = first.call(_make_view)
    view_b = second.call(_make_view)
    ticks = second.call(_record_ticks, view_b.widget)
    # Both scheduler tasks are running before the first session goes.
    _wait_for(lambda: len(ticks) >= 1)

    first.end()

    assert view_a.widget.get_closed()
    assert not view_b.widget.get_closed()
    before = len(ticks)
    _wait_for(lambda: len(ticks) >= before + 3)
    assert set(ticks) == {"kernel-b"}
    second.call(view_b.close)


def test_one_canvas_group_per_loop(kernels):
    first, second = kernels
    group = first.call(canvas_group)

    assert first.call(canvas_group) is group
    assert second.call(canvas_group) is not group


def test_without_a_loop_the_group_is_the_default():
    assert canvas_group() is AnywidgetRenderCanvas._rc_canvas_group


def test_a_group_is_made_anew_for_a_new_loop_on_the_same_thread():
    async def _group():
        return canvas_group()

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(asyncio.run, _group()).result(TIMEOUT_S)
        second = pool.submit(asyncio.run, _group()).result(TIMEOUT_S)

    assert first is not second


# -- messages ---------------------------------------------------------------


def test_a_message_on_another_thread_is_handled_by_the_owner_in_order(kernels):
    owner, subshell = kernels
    widget = owner.call(_Probe)

    for value in range(1, 21):
        subshell.call(widget._handle_msg, _update(value=value))
    owner.flush()

    assert widget.seen == [(value, "kernel-a") for value in range(1, 21)]


def test_a_message_from_a_thread_without_a_loop_goes_to_the_owner(kernels):
    widget = kernels[0].call(_Probe)

    widget._handle_msg(_update(value=3))
    kernels[0].flush()

    assert widget.seen == [(3, "kernel-a")]


def test_a_message_on_the_owner_is_handled_at_once(kernels):
    owner = kernels[0]
    widget = owner.call(_Probe)

    def _deliver():
        widget._handle_msg(_update(value=7))
        return list(widget.seen)

    assert owner.call(_deliver) == [(7, "kernel-a")]


def test_a_widget_built_without_a_loop_handles_messages_where_they_arrive(kernels):
    widget = _Probe()

    kernels[0].call(widget._handle_msg, _update(value=5))

    assert widget.seen == [(5, "kernel-a")]


def test_a_message_for_an_ended_owner_is_dropped(kernels):
    owner, other = kernels
    widget = owner.call(_Probe)
    owner.end()

    other.call(widget._handle_msg, _update(value=1))

    assert widget.seen == []


def test_the_canvas_handles_messages_on_its_owner(kernels):
    owner, subshell = kernels
    view = owner.call(_make_view)
    seen: list[str] = []
    view.widget.listener = view.widget.listener._replace(
        on_connected=lambda: seen.append(threading.current_thread().name)
    )
    resize = {
        "type": "resize",
        "width": 64,
        "height": 48,
        "pwidth": 64,
        "pheight": 48,
        "ratio": 1.0,
        "timestamp": 0,
    }

    subshell.call(
        view.widget._handle_msg,
        {"content": {"data": {"method": "custom", "content": resize}}, "buffers": []},
    )
    owner.flush()

    assert seen == ["kernel-a"]
    owner.call(view.close)


def _cellier_widget_classes() -> list[type]:
    for module in pkgutil.walk_packages(
        cellier.gui.anywidget.__path__, "cellier.gui.anywidget."
    ):
        importlib.import_module(module.name)

    def _walk(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from _walk(sub)

    return [c for c in _walk(anywidget.AnyWidget) if c.__module__.startswith("cellier")]


def test_the_base_class_is_public():
    assert cellier.gui.anywidget.CellierAnyWidget is CellierAnyWidget
    assert "CellierAnyWidget" in cellier.gui.anywidget.__all__


def test_every_cellier_widget_is_owned_by_its_loop():
    classes = _cellier_widget_classes()

    assert len(classes) > 15
    assert [c for c in classes if not issubclass(c, LoopOwned)] == []


# -- drawing ----------------------------------------------------------------


def test_two_threads_never_draw_at_once(kernels, monkeypatch):
    active = 0
    worst = 0
    drawn = 0
    count_lock = threading.Lock()

    def _inner(self) -> None:
        nonlocal active, worst, drawn
        with count_lock:
            active += 1
            worst = max(worst, active)
        time.sleep(0.02)
        with count_lock:
            active -= 1
            drawn += 1

    monkeypatch.setattr(CanvasView, "_draw_frame_inner", _inner)
    views = [kernel.call(_make_view) for kernel in kernels]
    start = threading.Barrier(2)

    def _draw(view):
        start.wait(TIMEOUT_S)
        for _ in range(5):
            view._draw_frame()

    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(kernel.call, _draw, view)
            for kernel, view in zip(kernels, views, strict=True)
        ]
        for future in futures:
            future.result(TIMEOUT_S)

    assert drawn == 10
    assert worst == 1
    for kernel, view in zip(kernels, views, strict=True):
        kernel.call(view.close)
