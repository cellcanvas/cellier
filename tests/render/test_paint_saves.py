"""Painting a multiscale store that answers late, or not at all.

The store's reads and writes can be held back or made to fail, so a test
decides what has arrived when it looks, and nothing depends on timing.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import pytest
import tensorstore as ts
from pydantic import PrivateAttr
from scipy.ndimage import binary_dilation, binary_erosion

from cellier.controller import CellierController
from cellier.data import MultiscaleZarrDataStore
from cellier.events._events import (
    CanvasMouseMove2DEvent,
    CanvasMousePress2DEvent,
    CanvasMouseRelease2DEvent,
)
from cellier.render.block_cache._image_residency import unpack_keys
from cellier.render.scheduling import Tier
from cellier.visuals import MultiscaleLabelRenderConfig
from tests.render._masked import lazy_store
from tests.render.conftest import drain_loading

if TYPE_CHECKING:
    from collections.abc import Callable

SHAPE = (8, 64, 64)
TIMEOUT_S = 20.0
NEW = 9


class Gate:
    """Lets work through, or holds it until the gate is opened again.

    Held work is a future that is not done.  It must not block the callback it
    comes from: tensorstore can leave other reads and writes waiting behind a
    blocked callback, even with threads to spare.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_open = True
        self._held: list[tuple[ts.Promise, Callable[[], None]]] = []
        self._timer: threading.Timer | None = None

    def clear(self) -> None:
        """Hold what comes from now on; it fails if it is held too long."""
        with self._lock:
            self._is_open = False
            if self._timer is None:
                self._timer = threading.Timer(TIMEOUT_S, self._give_up)
                self._timer.daemon = True
                self._timer.start()

    def set(self) -> None:
        """Do all that is held, and hold nothing more."""
        for promise, work in self._open():
            try:
                work()
            except Exception as error:
                promise.set_exception(error)
            else:
                promise.set_result(None)

    def run(self, work: Callable[[], None]) -> ts.Future | None:
        """Do *work* now, or return the future of doing it later."""
        with self._lock:
            if not self._is_open:
                promise, future = ts.Promise.new()
                self._held.append((promise, work))
                return future
        work()
        return None

    def _open(self) -> list[tuple[ts.Promise, Callable[[], None]]]:
        with self._lock:
            self._is_open = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            held, self._held = self._held, []
        return held

    def _give_up(self) -> None:
        for promise, _work in self._open():
            promise.set_exception(TimeoutError("the test held this for too long"))


class Disk:
    """The arrays of a pyramid, and a switch for reading and for writing."""

    def __init__(self, data: np.ndarray) -> None:
        self.levels = [data.copy(), data[::2, ::2, ::2].copy()]
        self.may_read = Gate()
        self.may_write = Gate()
        self.read_error: str | None = None
        self.write_error: str | None = None

    def open(self, level: int) -> ts.TensorStore:
        array = self.levels[level]

        def read(domain, chunk, _params) -> ts.Future | None:
            def work() -> None:
                if self.read_error:
                    raise OSError(self.read_error)
                chunk[...] = array[domain.index_exp]

            return self.may_read.run(work)

        def write(domain, chunk, _params) -> ts.Future | None:
            def work() -> None:
                if self.write_error:
                    raise OSError(self.write_error)
                # tensorstore also hands over, as zeros, the chunks that the
                # transaction only read.  It does so for virtual chunks alone,
                # not for zarr, and no data here is all zero.
                if np.any(chunk):
                    array[domain.index_exp] = chunk

            return self.may_write.run(work)

        chunks = ts.ChunkLayout(
            read_chunk_shape=(8, 16, 16), write_chunk_shape=(8, 16, 16)
        )
        return ts.virtual_chunked(
            read,
            write,
            dtype=ts.int32,
            shape=array.shape,
            chunk_layout=chunks,
        )


class HeldStore(MultiscaleZarrDataStore):
    """A multiscale store that reads and writes a `Disk`."""

    _disk: Disk | None = PrivateAttr(default=None)

    def _open_ts_handles(self, context, recheck):
        if self._disk is None:  # constructing
            return super()._open_ts_handles(context, recheck)
        return [self._disk.open(level) for level in range(2)]


class Session:
    """A labels visual on an offscreen canvas, and a paint session on it."""

    def __init__(self, tmp_path, data=None, canvas=128, **options) -> None:
        if data is None:
            data = np.ones(SHAPE, np.int32)
            data[:, :, 32:] = 2
        fields = lazy_store(tmp_path, "labels", data).model_dump(
            include={"zarr_path", "scale_names", "level_scales", "level_translations"}
        )
        self.store = HeldStore.from_scale_and_translation(**fields, name="labels")
        self.disk = self.store._disk = Disk(data)
        self.store._reopen_ts_stores()
        self.original = data.copy()
        self.controller = CellierController(gui="offscreen")
        self.scene = self.controller.add_scene(
            coordinate_system=[(axis, "space") for axis in "zyx"],
            displayed_axes=("y", "x"),
            name="scene",
            render_modes={"2d", "3d"},
        )
        self.visual = self.controller.add_labels_multiscale(
            self.store,
            self.scene.id,
            render_config=MultiscaleLabelRenderConfig(
                block_size=16, gpu_budget_bytes=2**24, gpu_budget_bytes_2d=2**24
            ),
        )
        self.controller.add_canvas(self.scene.id, canvas_size=(canvas, canvas))
        (self.canvas_id,) = self.controller.get_canvas_ids(self.scene.id)
        self.view = self.controller.get_canvas_view(self.canvas_id)
        self.options = {"brush_value": NEW, "brush_radius_voxels": 3.0, **options}

    async def start(self, z: float = 4.0) -> Session:
        self.controller.update_slice_indices(self.scene.id, {0: z})
        self.controller.fit_camera(self.scene.id)
        self.controller.reslice_all()
        await drain_loading(self.controller)
        self.draw()
        self.paint = self.controller.add_paint_controller(
            self.visual.id, self.canvas_id, **self.options
        )
        return self

    def draw(self) -> np.ndarray:
        return np.asarray(self.view.widget.draw()).copy()

    def stroke(self, *at: tuple[float, float], z: float = 4.0, release=True) -> None:
        gesture = uuid4()
        kinds = [CanvasMousePress2DEvent]
        kinds += [CanvasMouseMove2DEvent] * (len(at) - 1)
        if release:
            kinds, at = [*kinds, CanvasMouseRelease2DEvent], (*at, at[-1])
        for kind, (y, x) in zip(kinds, at, strict=True):
            self.controller._outgoing_events.emit(
                kind(
                    source_id=self.canvas_id,
                    scene_id=self.scene.id,
                    world_coordinate=np.array([z, y, x]),
                    pick_info=None,
                    button=1,
                    buttons=(1,),
                    gesture_id=gesture,
                )
            )

    async def until(self, condition) -> None:
        """Run the event loop until *condition*."""
        async with asyncio.timeout(TIMEOUT_S):
            while not condition():
                await asyncio.sleep(0.002)

    @property
    def over(self) -> bool:
        """Whether the session has ended and left nothing behind."""
        return not self.controller._paint_sessions

    def assert_saved(self, painted: np.ndarray) -> None:
        """Every level holds *painted*, thinned out."""
        np.testing.assert_array_equal(self.disk.levels[0], painted)
        np.testing.assert_array_equal(self.disk.levels[1], painted[::2, ::2, ::2])

    def painted(self, *at, z: int = 4, radius: float = 3.0) -> np.ndarray:
        """The original data with a ball of paint at each of *at*."""
        data = self.original.copy()
        every = np.argwhere(np.ones(data.shape))
        for y, x in at:
            near = every[np.linalg.norm(every - (z, y, x), axis=1) <= radius]
            data[tuple(near.T)] = NEW
        return data


@pytest.fixture
async def session(tmp_path):
    made = []

    def make(**options) -> Session:
        made.append(Session(tmp_path, **options))
        return made[-1]

    yield make
    for one in made:
        one.disk.may_read.set()
        one.disk.may_write.set()
        # A read that finishes while it is cancelled calls back into the event
        # loop, which may be closed by then, so let them all finish first.
        await drain_loading(one.controller)
        one.controller.close()


def _inside(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The pixels that changed, without the rim that is blended with what is around."""
    changed = (before != after).any(axis=-1)
    inside = binary_erosion(changed, np.ones((3, 3)), iterations=4)
    assert inside.sum() > 20
    return inside


# -- painting does not wait --------------------------------------------------------


async def test_paint_shows_before_the_store_has_answered(session):
    s = await session().start()
    before = s.draw()
    s.disk.may_read.clear()

    s.stroke((20, 12), (20, 24))  # would hang if it waited

    _inside(before, s.draw())


async def test_undo_waits_for_what_was_painted_over(session):
    s = await session().start()
    before = s.draw()
    s.disk.may_read.clear()
    s.stroke((20, 28), (20, 36))  # over two labels
    threading.Timer(0.1, s.disk.may_read.set).start()

    s.paint.undo()

    np.testing.assert_array_equal(s.draw(), before)
    s.paint.commit()
    await s.paint.wait_until_saved()
    s.assert_saved(s.original)


async def test_commit_waits_for_what_was_painted_over(session):
    s = await session().start()
    s.disk.may_read.clear()
    s.stroke((20, 20))
    s.paint.commit()
    await asyncio.sleep(0.05)
    assert s.paint.is_saving
    np.testing.assert_array_equal(s.disk.levels[0], s.original)

    s.disk.may_read.set()
    await s.paint.wait_until_saved()

    s.assert_saved(s.painted((20, 20)))


async def test_undo_after_a_failed_read_can_be_tried_again(session):
    s = await session().start()
    s.disk.read_error = "no answer"
    s.stroke((20, 20))
    with pytest.raises(Exception, match="no answer"):
        s.paint.undo()

    s.disk.read_error = None
    # The read that failed was started again at once, and may have failed too.
    for _ in range(2):
        try:
            s.paint.undo()
            break
        except Exception:
            continue
    s.paint.commit()
    await s.paint.wait_until_saved()
    s.assert_saved(s.original)


async def test_undo_goes_back_to_earlier_paint(session):
    """A voxel painted twice goes back to the first colour, then to the data."""
    s = await session().start()
    original = s.draw()
    s.stroke((20, 20))
    first = s.draw()
    s.paint.brush_value = 5
    s.stroke((20, 21))

    s.paint.undo()
    np.testing.assert_array_equal(s.draw(), first)
    s.paint.undo()
    np.testing.assert_array_equal(s.draw(), original)


# -- saving in the background --------------------------------------------------------


async def test_the_viewer_goes_on_during_a_commit(session):
    data = np.ones((48, 64, 64), np.int32)
    data[32:] = 3
    s = await session(data=data).start()
    s.disk.may_write.clear()
    s.stroke((20, 20))
    s.paint.commit()
    assert s.paint.is_saving
    assert s.view._controller_2d.enabled  # the camera is free at once
    before = s.draw()

    # A slice away from the paint is loaded and shown.  (tensorstore makes a
    # read of a chunk wait while that chunk is written.)
    s.controller.update_slice_indices(s.scene.id, {0: 40.0})
    async with asyncio.timeout(TIMEOUT_S / 2):
        await drain_loading(s.controller)
    assert (s.draw() != before).any(axis=-1).mean() > 0.5
    assert s.paint.is_saving

    s.disk.may_write.set()
    await s.until(lambda: s.over)
    s.assert_saved(s.painted((20, 20)))


@pytest.mark.parametrize(
    ("canvas", "level"), [(128, 1), (40, 2)], ids=["fine level", "coarse level"]
)
@pytest.mark.parametrize("how", ["commit", "autosave"])
async def test_a_save_changes_nothing_on_the_screen(session, how, canvas, level):
    """Not the new paint, nor earlier paint and labels beside it."""
    s = await session(canvas=canvas).start()
    s.stroke((4, 10), (4, 50))
    s.paint._do_autosave()
    await s.until(lambda: not s.paint._saves)
    before = s.draw()
    s.paint.brush_value = 5
    s.paint.brush_radius_voxels = 10.0
    s.stroke((20, 20), (20, 44))  # reaches into the same bricks
    shown = s.draw()
    (cache,) = s.controller.render_manager.scheduler.core._caches.values()
    wanted = cache.registry.tier == int(Tier.VISIBLE)
    assert level in unpack_keys(cache.registry.key[wanted])[0]

    after = []  # the frames once the cover is gone
    anything_else = np.ones(shown.shape[:2], bool)
    if level > 1:
        # Coarser data has a coarser rim than the paint that covers it.
        new = (shown != before).any(axis=-1)
        anything_else = ~binary_dilation(new, iterations=2) | binary_erosion(
            new, np.ones((3, 3)), iterations=4
        )

    async def look(until, where=...) -> None:
        n_frames = 0
        while n_frames < 10 or not until():
            covered = bool(s.paint._saves)
            frame = s.draw()
            np.testing.assert_array_equal(frame[where], shown[where])
            if not covered:
                after.append(frame)
            n_frames += 1
            await asyncio.sleep(0.002)

    async with asyncio.timeout(TIMEOUT_S):
        # While it is written, ...
        s.disk.may_write.clear()
        s.paint.commit() if how == "commit" else s.paint._do_autosave()
        await look(until=lambda: True)
        # ... while it is in the store but not loaded, ...
        invalidate = s.paint._invalidate

        def hold_loading(regions):
            s.disk.may_read.clear()
            return invalidate(regions)

        s.paint._invalidate = hold_loading
        s.disk.may_write.set()
        await look(until=lambda: not s.paint.is_saving)
        assert s.paint._saves
        # ... and as it arrives.
        s.disk.may_read.set()
        await look(until=lambda: not s.paint._saves, where=anything_else)

    # The cover is gone, and what is shown is what is in the store.
    gfx = s.controller.render_manager._scenes[s.scene.id].get_visual(s.visual.id)
    assert gfx._paint_slot_manager.n_allocated == 0
    await look(until=lambda: True, where=anything_else)
    assert s.over == (how == "commit")
    s.controller.render_manager.invalidate_store(s.store.id)
    await drain_loading(s.controller)
    for frame in after:
        np.testing.assert_array_equal(frame, s.draw())


async def test_a_save_loads_only_what_was_painted_again(session):
    s = await session().start()
    core = s.controller.render_manager.scheduler.core
    read = []
    core.trace = lambda kind, what: read.append(what[1]) if kind == "issue" else None
    s.stroke((24, 40))  # radius 3, in the middle of a brick of 16

    s.paint._do_autosave()
    await s.until(lambda: not s.paint._saves)

    levels, _, grids = unpack_keys(np.array(read))
    fine = grids[levels == 1]
    assert fine[:, :2].tolist() == [[1, 2]]


async def test_strokes_during_a_save_belong_to_the_next(session):
    s = await session().start()
    s.stroke((20, 20))
    s.disk.may_write.clear()
    s.paint._do_autosave()
    s.stroke((40, 40))
    both = s.draw()
    s.disk.may_write.set()
    await s.until(lambda: not s.paint._saves)
    s.assert_saved(s.painted((20, 20)))
    np.testing.assert_array_equal(s.draw(), both)

    s.paint._do_autosave()
    await s.until(lambda: not s.paint._saves)
    s.assert_saved(s.painted((20, 20), (40, 40)))
    assert s.paint.autosave_count == 2

    # Undo reaches back before both saves.
    s.paint.undo()
    s.paint.undo()
    s.paint.commit()
    await s.paint.wait_until_saved()
    s.assert_saved(s.original)


async def test_an_undo_during_the_save_of_its_stroke(session):
    s = await session().start()
    before = s.draw()
    s.stroke((20, 20))
    s.disk.may_write.clear()
    s.paint._do_autosave()
    s.paint.undo()
    np.testing.assert_array_equal(s.draw(), before)
    s.disk.may_write.set()
    await s.until(lambda: not s.paint._saves)
    np.testing.assert_array_equal(s.draw(), before)
    s.paint.commit()
    await s.paint.wait_until_saved()
    s.assert_saved(s.original)


async def test_a_commit_during_an_autosave_saves_both(session):
    s = await session().start()
    s.stroke((20, 20))
    s.disk.may_write.clear()
    s.paint._do_autosave()
    s.stroke((40, 40))
    s.paint.commit()
    s.disk.may_write.set()
    await s.until(lambda: s.over)
    s.assert_saved(s.painted((20, 20), (40, 40)))


async def test_an_abort_during_an_autosave_keeps_what_is_being_saved(session):
    s = await session().start()
    s.stroke((20, 20))
    first = s.draw()
    s.disk.may_write.clear()
    s.paint._do_autosave()
    s.stroke((40, 40))
    s.paint.abort()
    np.testing.assert_array_equal(s.draw(), first)
    s.disk.may_write.set()
    await s.until(lambda: s.over)
    s.assert_saved(s.painted((20, 20)))
    np.testing.assert_array_equal(s.draw(), first)


async def test_autosave_needs_no_qt_application(session):
    """A timer on the event loop, in every toolkit, and only while there is paint."""
    s = await session(autosave_interval_s=0.05).start()
    assert s.paint._autosave_handle is None
    s.stroke((20, 20), release=False)
    await s.until(lambda: s.paint.autosave_count == 1)
    s.assert_saved(s.painted((20, 20)))
    assert s.paint.last_autosave_time is not None
    assert s.paint._autosave_handle is None


# -- saves that fail --------------------------------------------------------------


@pytest.mark.parametrize("error", ["write_error", "read_error"])
async def test_a_failed_commit_keeps_the_paint_and_the_session(session, error, caplog):
    s = await session().start()
    before = s.draw()
    setattr(s.disk, error, "disk full")
    s.stroke((20, 20))
    shown = s.draw()
    s.paint.commit()
    with pytest.raises(Exception, match="disk full"):
        await s.paint.wait_until_saved()

    assert "Saving paint failed" in caplog.text
    assert "disk full" in str(s.paint.last_save_error)
    np.testing.assert_array_equal(s.draw(), shown)
    assert not s.view._controller_2d.enabled  # painting again
    setattr(s.disk, error, None)
    s.stroke((40, 40))
    s.paint.undo()
    np.testing.assert_array_equal(s.draw(), shown)
    s.paint.redo()
    # A read that failed was started again at once, and may have failed too.
    await s.until(lambda: not s.paint.is_saving)
    for _ in range(2):
        s.paint.commit()
        try:
            await s.paint.wait_until_saved()
            break
        except Exception:
            continue

    s.assert_saved(s.painted((20, 20), (40, 40)))
    assert s.paint.last_save_error is None
    await s.until(lambda: s.over)
    assert (s.draw() != before).any()


async def test_a_commit_writes_the_paint_of_an_autosave_that_failed(session, caplog):
    s = await session().start()
    s.disk.may_write.clear()
    s.disk.write_error = "disk full"
    s.stroke((20, 20))
    s.paint._do_autosave()
    autosave = s.paint._saves[0].job
    s.stroke((40, 40))
    s.paint.commit()
    # The commit follows on the same thread; let it start only once it can write.
    autosave.add_done_callback(lambda _job: setattr(s.disk, "write_error", None))
    s.disk.may_write.set()
    await s.until(lambda: s.over)
    s.assert_saved(s.painted((20, 20), (40, 40)))


async def test_a_failed_autosave_is_tried_again(session, caplog):
    s = await session(autosave_interval_s=0.05).start()
    s.disk.write_error = "disk full"
    s.stroke((20, 20))
    await s.until(lambda: s.paint.last_save_error is not None)
    s.disk.write_error = None
    await s.until(lambda: s.paint.autosave_count == 1)
    s.assert_saved(s.painted((20, 20)))


# -- the end ------------------------------------------------------------------------


@pytest.mark.parametrize("during", ["commit", "autosave", "both"])
async def test_closing_the_viewer_waits_for_the_save(session, during):
    s = await session().start()
    s.disk.may_write.clear()
    s.stroke((20, 20))
    expected = [(20, 20)]
    if during != "commit":
        s.paint._do_autosave()
    if during == "both":
        s.stroke((40, 40))
        expected.append((40, 40))
    if during != "autosave":
        s.paint.commit()
    threading.Timer(0.1, s.disk.may_write.set).start()

    s.controller.close()

    s.assert_saved(s.painted(*expected))
    assert s.over and not s.paint.is_saving


async def test_a_save_outlives_its_visual(session):
    s = await session().start()
    s.disk.may_write.clear()
    s.stroke((20, 20))
    s.paint.commit()
    s.controller.remove_visual(s.visual.id)
    s.disk.may_write.set()
    await s.until(lambda: s.over)
    s.assert_saved(s.painted((20, 20)))


def test_without_an_event_loop_a_commit_waits(session):
    s = session()
    asyncio.run(s.start())
    s.stroke((20, 20))
    s.paint.commit()
    s.assert_saved(s.painted((20, 20)))
    assert s.over


async def test_the_cache_settings_are_locked_only_while_saving(session):
    s = await session().start()
    s.stroke((20, 20))
    s.store.cache_pool_bytes = 2**20
    s.disk.may_write.clear()
    s.paint.commit()
    await s.until(lambda: s.paint.transaction is not None)
    with pytest.raises(RuntimeError, match="commit or autosave"):
        s.store.cache_pool_bytes = 2**21
    s.disk.may_write.set()
    await s.until(lambda: s.over)
    s.store.cache_pool_bytes = 2**21
    s.assert_saved(s.painted((20, 20)))


# -- the slice in view ----------------------------------------------------------------


async def test_paint_shows_only_on_the_slices_it_is_in(session):
    s = await session().start()
    clean = s.draw()
    s.stroke((20, 20))  # radius 3: slices 1 to 7
    middle = s.draw()

    async def show(z: float) -> np.ndarray:
        s.controller.update_slice_indices(s.scene.id, {0: z})
        await drain_loading(s.controller)
        return s.draw()

    np.testing.assert_array_equal(await show(0.0), clean)
    edge = await show(6.0)
    assert 0 < (edge != clean).sum() < (middle != clean).sum()
    np.testing.assert_array_equal(await show(4.0), middle)


async def test_undo_shows_the_labels_of_the_slice_in_view(session):
    """The brush reaches slices with other labels; they must not show here."""
    data = np.broadcast_to(np.arange(1, 9)[:, None, None], SHAPE).astype(np.int32)
    s = await session(data=data).start()
    clean = s.draw()
    s.stroke((20, 20))
    s.paint.undo()
    np.testing.assert_array_equal(s.draw(), clean)


async def test_paint_survives_a_look_in_3d(session):
    s = await session().start()
    s.stroke((20, 20))
    shown = s.draw()
    for axes in ((0, 1, 2), (1, 2)):
        s.controller.set_displayed_axes(s.scene.id, axes)
        await drain_loading(s.controller)
    np.testing.assert_array_equal(s.draw(), shown)
