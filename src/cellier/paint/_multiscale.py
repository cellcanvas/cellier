"""Paint controller for multiscale (zarr-backed) label data stores.

A brush step
------------
1. Starts reading what the store holds under the brush, for undo, and does
   not wait for it (`PendingValues`).
2. Adds the new values to the `UnsavedPaint`, in memory, and marks the
   level-0 bricks they are in.
3. Writes the values of the slice in view into the visual's GPU paint cache,
   the *cover*.  The shader draws it over the data, so paint shows on the next
   frame and nothing is loaded for it.

A save (commit or autosave)
---------------------------
1. Sets the unsaved paint aside as a `_Save`.  Paint made from now on belongs
   to the next one.
2. On a worker thread: waits for the old values still being read, then writes
   the paint and the coarser levels over it in one transaction.
3. Back on the event loop: has the visual load the saved bricks again.  The
   cover stays until they are on the GPU, so the old data never shows.

If a save fails, its paint goes back under the unsaved paint, and the session
goes on (also after a failed commit).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

from cellier.events._events import (
    DimsChangedEvent,
    ResliceProgressEvent,
    TransformChangedEvent,
)
from cellier.paint._abstract import AbstractPaintController, _nearest_voxel
from cellier.paint._history import PendingValues
from cellier.paint._pyramid import rebuild_pyramid
from cellier.paint._unsaved import UnsavedPaint
from cellier.paint._write_buffer import TensorStoreWriteBuffer, _voxel_indices_to_vindex
from cellier.paint._write_layer import BrickKey, WriteLayer

if TYPE_CHECKING:
    from concurrent.futures import Future
    from uuid import UUID

    import tensorstore as ts

    from cellier.controller import CellierController
    from cellier.paint._history import PaintStrokeCommand

_LOGGER = logging.getLogger(__name__)


@dataclass(eq=False)
class _Save:
    """Paint on its way to the store."""

    paint: UnsavedPaint
    bricks: set[BrickKey]
    #: Old values that must arrive before the store changes.
    reads: list[PendingValues]
    #: The save before this one.  If it fails, this one writes its paint too.
    previous: _Save | None
    job: Future | None = None
    buffer: TensorStoreWriteBuffer | None = None
    #: `MultiscalePaintController._on_save_done` has run.
    handled: bool = False
    #: In the store, and being loaded again.
    written: bool = False
    waiters: list[asyncio.Future] = field(default_factory=list)


class MultiscalePaintController(AbstractPaintController):
    """Paint controller for OME-Zarr / multiscale-zarr data stores.

    Paint is kept in memory, and shown at once, until the session is committed
    or aborted or an autosave writes it (see *autosave_interval_s*).  Saves run
    in the background: the viewer goes on drawing and taking input, and the
    paint stays on the screen until the saved data is loaded.

    Parameters
    ----------
    cellier_controller :
    visual_id :
    scene_id :
    canvas_id :
    data_store :
        The store behind a ``MultiscaleLabelVisual``: an
        ``OMEZarrLabelDataStore`` or a ``MultiscaleZarrDataStore``.  Paint
        is written through the store's open tensorstore handles, which a
        store opens when it is constructed; ``ValueError`` if it has none.
    visual_block_size :
        Tile / brick side length used by the visual's render config.
        Must match the ``MultiscaleLabelRenderConfig.block_size`` of the
        rendered visual.
    displayed_axes :
        The two data-array axes currently displayed in 2D for the bound
        canvas, in ``(row_axis, col_axis)`` order.  3D paint feedback is
        not supported; passing a 3-tuple raises ``NotImplementedError``.
    brush_value : int
    brush_radius_voxels :
    history_depth :
    autosave_interval_s :
        Save paint this many seconds after it was made, on the running
        ``asyncio`` event loop.  A saved write is permanent: `abort` then
        discards only the paint made after it.  ``None`` disables
        autosave.
    """

    def __init__(
        self,
        cellier_controller: CellierController,
        visual_id: UUID,
        scene_id: UUID,
        canvas_id: UUID,
        data_store: Any,
        visual_block_size: int,
        displayed_axes: tuple[int, ...],
        brush_value: int = 1,
        brush_radius_voxels: float = 2.0,
        history_depth: int = 100,
        autosave_interval_s: float | None = None,
    ) -> None:
        if len(displayed_axes) != 2:
            raise NotImplementedError(
                "MultiscalePaintController currently only supports 2-D "
                f"displayed-axis configurations; got {displayed_axes!r}.  "
                "3-D paint feedback is not supported yet."
            )
        if not data_store._ts_stores:
            raise ValueError(
                "data_store has no open tensorstore handles; ensure "
                "model_post_init has run."
            )

        self._data_store = data_store
        self._data_shape: tuple[int, ...] = tuple(
            int(d) for d in data_store.level_shapes[0]
        )
        self._displayed_axes: tuple[int, int] = tuple(displayed_axes)  # type: ignore[assignment]
        self._store_dtype: np.dtype = data_store.dtype

        # The paint in no save yet: its voxels, the bricks they are in, and
        # the reads of what they replaced.
        self._unsaved = UnsavedPaint(
            self._data_shape,
            self._displayed_axes,
            int(visual_block_size),
            self._store_dtype,
        )
        self._write_layer = WriteLayer(
            data_store_id=data_store.id, block_size=int(visual_block_size)
        )
        self._reads: list[PendingValues] = []
        #: Saves that are running, or written and being loaded; oldest first.
        self._saves: list[_Save] = []
        self._worker: ThreadPoolExecutor | None = None
        #: The commit that ends the session, while it runs.
        self._commit_save: _Save | None = None
        #: The session has ended (a save may still be running).
        self._ended = False
        self._last_save_error: Exception | None = None

        self._autosave_interval_s: float | None = autosave_interval_s
        self._autosave_handle: asyncio.TimerHandle | None = None
        self._autosave_count: int = 0
        self._last_autosave_time: datetime | None = None

        # Whether anything is in the cover, and the slice it was drawn for.
        self._cover_used = False
        self._cover_view: tuple[tuple[int, ...], dict[int, int]] | None = None

        super().__init__(
            cellier_controller=cellier_controller,
            visual_id=visual_id,
            scene_id=scene_id,
            canvas_id=canvas_id,
            data_store_id=data_store.id,
            brush_value=brush_value,
            brush_radius_voxels=brush_radius_voxels,
            history_depth=history_depth,
        )

        # While it is registered the store checks its cached chunks on every
        # read, and refuses a new cache pool while `transaction` is open.
        data_store.register_paint_writer(self)

        # The cover outlives the session, so it has an owner of its own.
        self._cover_id: UUID = uuid4()
        for event_type, handler, entity_id in (
            (DimsChangedEvent, self._on_view_changed, scene_id),
            (TransformChangedEvent, self._on_view_changed, visual_id),
            (ResliceProgressEvent, self._on_loading, visual_id),
        ):
            cellier_controller._outgoing_events.subscribe(
                event_type, handler, entity_id=entity_id, owner_id=self._cover_id
            )

    @property
    def transaction(self) -> ts.Transaction | None:
        """The transaction of a running save, or ``None``."""
        for save in self._saves:
            if save.buffer is not None and save.buffer.transaction is not None:
                return save.buffer.transaction
        return None

    # ------------------------------------------------------------------
    # AbstractPaintController hooks
    # ------------------------------------------------------------------

    def _read_old_values(self, voxel_indices: np.ndarray) -> np.ndarray | PendingValues:
        """The newest paint on each voxel; where there is none, ask the store."""
        values = np.zeros(len(voxel_indices), self._store_dtype)
        missing = np.ones(len(voxel_indices), bool)
        for paint in reversed(self._layers()):
            rows = np.flatnonzero(missing)
            if rows.size == 0:
                break
            found, painted = paint.read(voxel_indices[rows])
            values[rows[painted]] = found[painted]
            missing[rows[painted]] = False
        if not missing.any():
            return values
        store = self._data_store._ts_stores[0]
        where = _voxel_indices_to_vindex(voxel_indices[missing])
        pending = PendingValues(values, missing, lambda: store.vindex[where].read())
        self._reads.append(pending)
        return pending

    def _write_values(self, voxel_indices: np.ndarray, values: np.ndarray) -> None:
        """Keep the paint in memory and draw it."""
        if voxel_indices.shape[0] == 0:
            return
        values = values.astype(self._store_dtype, copy=False)
        self._unsaved.write(voxel_indices, values)
        for key in self._write_layer.voxels_to_brick_keys(voxel_indices):
            self._write_layer.mark_dirty(key)
        self._add_to_cover(voxel_indices, values)
        self._arm_autosave()

    def _on_stroke_completed(self, command: PaintStrokeCommand) -> None:
        """Nothing to do: every brush step is already kept and drawn."""

    def undo(self) -> None:
        """Undo the most recent stroke.  Does nothing during a commit.

        Waits if the store has not yet delivered what the stroke painted
        over, and raises the store's error if it cannot; the stroke can then
        still be undone.
        """
        if self._commit_save is None:
            super().undo()

    def redo(self) -> None:
        """Redo the most recently undone stroke.  Does nothing during a commit."""
        if self._commit_save is None:
            super().redo()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def commit(self) -> None:
        """End the session and save its paint, in the background.

        Returns at once if an ``asyncio`` event loop is running, and when the
        paint is saved otherwise.  The camera is free from here on.  If the
        save fails, the error is logged, and the session goes on with its
        paint and its undo history: commit again, or abort.
        """
        if self._ended or self._commit_save is not None:
            return
        self._end_stroke()
        self._cancel_autosave()
        self._release_input()
        if not self._write_layer.dirty_keys() and not self.is_saving:
            self._end_session()
            return
        self._commit_save = self._start_save()
        if not _loop_is_running():  # then `_start_save` has waited for it
            self._on_save_done(self._commit_save)

    def abort(self) -> None:
        """End the session and discard its unsaved paint.

        Only paint made since the last save is discarded.  With
        ``autosave_interval_s`` set, paint from before the most recent
        autosave is already on disk, or being written, and stays.  Does
        nothing after `commit`, unless the commit failed.
        """
        if self._ended or self._commit_save is not None:
            return
        self._active_stroke = None
        self._brush_at = None
        self._cancel_autosave()
        self._release_input()
        self._unsaved = self._unsaved.empty_copy()
        self._write_layer.clear()
        self._reads = []
        self._draw_cover()
        self._end_session()

    def _end_session(self) -> None:
        """Take no more paint; what is still being saved goes on."""
        self._ended = True
        self._history.clear()
        if not self._saves:
            self._teardown()

    def _teardown(self) -> None:
        """Leave the viewer and the store."""
        self._ended = True
        self._cancel_autosave()
        self._controller._outgoing_events.unsubscribe_all(self._cover_id)
        self._data_store.unregister_paint_writer()
        if self._worker is not None:
            self._worker.shutdown(wait=False)
            self._worker = None
        super()._teardown()

    def _viewer_closing(self) -> None:
        """Wait for the saves that are running, then leave."""
        for save in list(self._saves):
            if not save.handled:
                error = save.job.exception()  # waits for the worker
                if error is not None:
                    self._report(error, "the viewer was closed, and it is lost")
                self._answer(save, error)
        self._saves.clear()
        self._teardown()

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    @property
    def is_saving(self) -> bool:
        """Whether paint is being written to the store now."""
        return any(not save.handled for save in self._saves)

    @property
    def last_save_error(self) -> Exception | None:
        """Why the latest commit or autosave failed, or ``None``."""
        return self._last_save_error

    async def wait_until_saved(self) -> None:
        """Wait for the commit or autosave that is running, if there is one.

        Returns when the paint is in the store.  The picture may still show
        the painted cover for a moment, until the saved data is loaded.

        Raises
        ------
        Exception
            The store's error, if the last running save failed.
        """
        running = [save for save in self._saves if not save.handled]
        if running:
            waiter = asyncio.get_running_loop().create_future()
            running[-1].waiters.append(waiter)
            await waiter

    def _start_save(self) -> _Save:
        """Hand the unsaved paint to the worker."""
        running = [save for save in self._saves if not save.handled]
        save = _Save(
            paint=self._unsaved,
            bricks=self._write_layer.dirty_keys(),
            reads=self._reads,
            previous=running[-1] if running else None,
        )
        self._unsaved = self._unsaved.empty_copy()
        self._write_layer.clear()
        self._reads = []
        self._saves.append(save)
        if self._worker is None:
            # One thread: saves reach the store in the order they were made.
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="cellier-paint")
        save.job = self._worker.submit(
            self._write_to_store, save, list(self._data_store._ts_stores)
        )
        if not _loop_is_running():
            save.job.exception()  # waits
            return save
        loop = asyncio.get_running_loop()

        def _done(_job: Future) -> None:
            # The loop may have been closed by the end of the program.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._on_save_done, save)

        save.job.add_done_callback(_done)
        return save

    def _write_to_store(self, save: _Save, stores: list[ts.TensorStore]) -> None:
        """Write a save to every level.  Runs on the worker thread."""
        parts = [save]
        previous = save.previous
        while previous is not None and previous.job.exception() is not None:
            parts.insert(0, previous)
            previous = previous.previous
        for part in parts:
            for read in part.reads:
                read.result()
        save.buffer = TensorStoreWriteBuffer(stores[0])
        try:
            for part in parts:
                save.buffer.stage(*part.paint.voxels())
            rebuild_pyramid(
                save.buffer.transaction,
                stores,
                self._data_store.level_scales,
                {key.grid_coords for part in parts for key in part.bricks},
                self._write_layer.block_size,
            )
            save.buffer.commit()
        except BaseException:
            save.buffer.abort()
            raise

    def _on_save_done(self, save: _Save) -> None:
        """Continue on the event loop once the worker has finished *save*."""
        if save.handled or save not in self._saves:
            return  # the viewer was closed meanwhile
        save.handled = True
        error = save.job.exception()
        if error is None:
            self._on_written(save)
        else:
            self._on_save_failed(save, error)
        self._answer(save, error)

    def _on_written(self, save: _Save) -> None:
        """Load the saved bricks again; the cover stays until they are there."""
        self._last_save_error = None
        done = self._saves[: self._saves.index(save) + 1]
        for part in done:
            part.written = True
        if save is self._commit_save:
            self._commit_save = None
            self._ended = True
            self._history.clear()
        else:
            self._autosave_count += 1
            self._last_autosave_time = datetime.now()
        self._invalidate_bricks(set().union(*(part.bricks for part in done)))
        if self._is_shown():
            self._controller.reslice_visual(self._visual_id)
        if _loop_is_running():
            self._drop_loaded()
        else:
            self._drop_written()  # nothing loads without an event loop
        if self._unsaved:
            self._arm_autosave()

    def _on_save_failed(self, save: _Save, error: BaseException) -> None:
        """Keep the paint of a save that failed."""
        if self._saves[-1] is not save:
            self._report(error, "the commit that is running saves this paint too")
            return
        failed = [part for part in self._saves if not part.written]
        self._saves = [part for part in self._saves if part.written]
        if self._ended:
            self._report(error, "the session was aborted meanwhile, and it is lost")
            self._draw_cover()
            if not self._saves:
                self._teardown()
            return
        self._report(error, "it is kept, for the next commit or autosave")
        for part in reversed(failed):
            self._unsaved.add_below(part.paint)
            for key in part.bricks:
                self._write_layer.mark_dirty(key)
            self._reads = part.reads + self._reads
        if save is self._commit_save:
            self._commit_save = None
            if self._canvas_id in self._controller._canvas_to_scene:
                self._take_input()
        self._arm_autosave()

    def _report(self, error: BaseException, what_now: str) -> None:
        self._last_save_error = error
        _LOGGER.error("Saving paint failed; %s.", what_now, exc_info=error)

    @staticmethod
    def _answer(save: _Save, error: BaseException | None) -> None:
        """Wake everyone in `wait_until_saved`."""
        for waiter in save.waiters:
            if waiter.done():
                continue
            if error is None:
                waiter.set_result(None)
            else:
                waiter.set_exception(error)

    # ------------------------------------------------------------------
    # Autosave
    # ------------------------------------------------------------------

    def _arm_autosave(self) -> None:
        """Save the unsaved paint in *autosave_interval_s*, if that is set."""
        if (
            not self._autosave_interval_s
            or self._autosave_handle is not None
            or self._ended
            or self._commit_save is not None
            or not _loop_is_running()  # the next brush step asks again
        ):
            return
        self._autosave_handle = asyncio.get_running_loop().call_later(
            self._autosave_interval_s, self._do_autosave
        )

    def _cancel_autosave(self) -> None:
        if self._autosave_handle is not None:
            self._autosave_handle.cancel()
            self._autosave_handle = None

    def _do_autosave(self) -> None:
        """Save the unsaved paint; the session and its undo history go on."""
        self._autosave_handle = None
        # While a save runs, its end arms the timer again.
        if self._unsaved and not self.is_saving:
            self._start_save()

    @property
    def autosave_count(self) -> int:
        """Number of autosaves completed this session."""
        return self._autosave_count

    @property
    def last_autosave_time(self) -> datetime | None:
        """Datetime of the most recent autosave, or None if none yet."""
        return self._last_autosave_time

    # ------------------------------------------------------------------
    # The cover: paint drawn over the loaded data
    # ------------------------------------------------------------------

    def _layers(self) -> list[UnsavedPaint]:
        """The paint the loaded data may not have yet, oldest first."""
        return [*(save.paint for save in self._saves), self._unsaved]

    def _is_shown(self) -> bool:
        """Whether the visual still exists."""
        return self._visual_id in self._controller._visual_to_scene

    def _view(self) -> tuple[tuple[int, ...], dict[int, int]] | None:
        """``(displayed axes, sliced axis -> voxel)``, or ``None`` in 3D."""
        if not self._is_shown():
            return None
        dims = self._controller._model.scenes[self._scene_id].dims
        displayed = tuple(dims.selection.displayed_axes)
        if len(displayed) != 2:
            return None
        world = np.zeros((1, len(dims.axis_labels)))
        for axis, position in dims.selection.slice_indices.items():
            world[0, axis] = position
        transform = self._controller.get_visual_model(self._visual_id).transform
        voxel = _nearest_voxel(transform.imap_coordinates(world)[0])
        voxel = np.clip(voxel, 0, np.asarray(self._data_shape) - 1)
        return displayed, {
            axis: int(at) for axis, at in enumerate(voxel) if axis not in displayed
        }

    def _add_to_cover(self, voxel_indices: np.ndarray, values: np.ndarray) -> None:
        """Draw the voxels that are in the slice in view."""
        self._cover_view = view = self._view()
        if view is None:
            return
        displayed, sliced = view
        shown = np.ones(len(voxel_indices), bool)
        for axis, at in sliced.items():
            shown &= voxel_indices[:, axis] == at
        if not shown.any():
            return
        self._cover_used = True
        # The cover holds label ids as float32.
        self._controller._patch_painted_tiles_2d(
            self._visual_id,
            voxel_indices[shown],
            values[shown].astype(np.float32),
            displayed,
        )

    def _draw_cover(self) -> None:
        """Draw the cover anew, for the slice in view."""
        if self._cover_used and self._is_shown():
            self._controller._clear_painted_tiles_2d(self._visual_id)
        self._cover_used = False
        self._cover_view = view = self._view()
        if view is not None:
            for paint in self._layers():
                self._add_to_cover(*paint.voxels(where=view[1]))

    def _on_view_changed(self, event: DimsChangedEvent | TransformChangedEvent) -> None:
        """Another slice, or other axes: other paint is in view."""
        rebuilt = getattr(event, "displayed_axes_changed", False)
        if rebuilt or self._view() != self._cover_view:
            self._draw_cover()

    def _on_loading(self, event: ResliceProgressEvent) -> None:
        self._drop_loaded()

    def _drop_loaded(self) -> None:
        """Forget written saves once all that is in view has been loaded."""
        if not any(save.written for save in self._saves):
            return
        progress = self._controller._render_manager.loading_progress(self._visual_id)
        # A brick that failed to load would leave a hole where the paint was.
        if progress is None or (progress.complete and not progress.failed):
            self._drop_written()

    def _drop_written(self) -> None:
        self._saves = [save for save in self._saves if not save.written]
        self._draw_cover()
        if self._ended and not self._saves:
            self._teardown()

    def _invalidate_bricks(self, bricks: set[BrickKey]) -> list[int]:
        """Drop GPU data over level-0 bricks, at every level.

        Each brick becomes a level-0 data region; the chunk scheduler drops
        the resident bricks and tiles of every atlas reading this store that
        overlap one, and fetches the wanted ones again.  Coarser levels are
        covered too: the save rewrote them.

        Returns
        -------
        list[int]
            The atlases touched.
        """
        if not bricks:
            return []
        bs = self._write_layer.block_size
        regions = tuple(
            tuple((g * bs, (g + 1) * bs) for g in key.grid_coords)
            for key in sorted(bricks)
        )
        return self._controller._invalidate_painted_regions(
            self._data_store.id, regions
        )

    def __repr__(self) -> str:
        return (
            f"<MultiscalePaintController visual={self._visual_id} "
            f"canvas={self._canvas_id} "
            f"unsaved_bricks={len(self._write_layer.dirty_keys())} "
            f"saving={self.is_saving} "
            f"history_depth={len(self._history._undo_stack)}>"
        )


def _loop_is_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


# Re-export BrickKey so callers can reach it via the paint package without
# touching private modules.
__all__ = ["BrickKey", "MultiscalePaintController"]
