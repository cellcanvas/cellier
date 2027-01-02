"""Shared base class for paint controllers."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import numpy as np

from cellier._rounding import round_half_up
from cellier.data._plane_clip import kept_points, plane_tuples
from cellier.events._events import (
    CanvasMouseMove2DEvent,
    CanvasMousePress2DEvent,
    CanvasMouseRelease2DEvent,
)
from cellier.paint._brush import brush_voxels
from cellier.paint._history import (
    ActiveStroke,
    CommandHistory,
    PaintStrokeCommand,
    PendingValues,
)

if TYPE_CHECKING:
    from cellier.controller import CellierController


class AbstractPaintController(ABC):
    """Minimal shared base for paint controllers.

    Owns: EventBus subscriptions, `CommandHistory`,
    `ActiveStroke` accumulation, and camera-controller locking on
    the bound canvas.

    A press starts a stroke, and every move and the release extend it: the
    brush is a ball of *brush_radius_voxels* that runs in a straight line
    from the last position to the new one.  A move with no button held means
    that the release was lost; it ends the stroke.  A press is ignored
    when it falls outside the data, and refused, with a ``UserWarning``,
    when the visual cannot be painted faithfully in the current view (for
    example a tilted 2D view of the data).  The brush skips voxels the
    visual's clipping planes cut away.

    Subclassing
    -----------
    A storage backend subclasses this and supplies:

    * ``_data_shape`` (tuple of int, the shape of the painted array),
      ``_displayed_axes`` (the two data axes the 2D view shows) and
      ``_store_dtype`` (the array's NumPy dtype), set *before* calling
      ``super().__init__``, which raises ``AttributeError`` otherwise.
    * ``_read_old_values`` and ``_write_values``: read and write the
      voxels a brush touches.
    * ``_on_stroke_completed``: called once per finished stroke, for
      example to flush or upload it.
    * ``commit`` and ``abort``: end the session.

    The underscored methods are hooks for subclasses, not for callers.

    Parameters
    ----------
    cellier_controller : CellierController
    visual_id : UUID
    scene_id : UUID
    canvas_id : UUID
        Mouse subscriptions are scoped to this canvas; its camera is held
        still for the session (in 2D and 3D), without changing the camera
        models' ``controller.enabled``, so saving during a session saves
        the user's setting.
    data_store_id : UUID
        Recorded on every `PaintStrokeCommand` for history
        attribution.
    brush_value : int
    brush_radius_voxels : float
    history_depth : int
    """

    def __init__(
        self,
        cellier_controller: CellierController,
        visual_id: UUID,
        scene_id: UUID,
        canvas_id: UUID,
        data_store_id: UUID,
        brush_value: int = 1,
        brush_radius_voxels: float = 2.0,
        history_depth: int = 100,
    ) -> None:
        self._id: UUID = uuid4()
        self._controller = cellier_controller
        self._visual_id = visual_id
        self._scene_id = scene_id
        self._canvas_id = canvas_id
        self._data_store_id = data_store_id
        self._brush_value = int(brush_value)
        self._brush_radius = float(brush_radius_voxels)
        self._history = CommandHistory(max_depth=history_depth)
        self._active_stroke: ActiveStroke | None = None
        # Where the active stroke's brush was last: the voxel, and the world
        # position along the axes the view slices.
        self._brush_at: tuple[np.ndarray, np.ndarray] | None = None
        self._last_refusal: str | None = None

        # Concrete subclasses must set ``_data_shape`` and ``_displayed_axes``
        # before calling super().__init__; validate here so failures surface
        # in the subclass constructor rather than silently late.
        if not hasattr(self, "_data_shape"):
            raise AttributeError(
                "Concrete paint controllers must set `_data_shape` "
                "before calling AbstractPaintController.__init__."
            )
        if not hasattr(self, "_displayed_axes"):
            raise AttributeError(
                "Concrete paint controllers must set `_displayed_axes` "
                "before calling AbstractPaintController.__init__."
            )
        if not hasattr(self, "_store_dtype"):
            raise AttributeError(
                "Concrete paint controllers must set `_store_dtype` "
                "before calling AbstractPaintController.__init__."
            )

        self._take_input()
        cellier_controller._paint_sessions[self._id] = self

    def _take_input(self) -> None:
        """Listen to the canvas's pointer, and hold its camera still."""
        for event_type, handler in (
            (CanvasMousePress2DEvent, self._on_mouse_press),
            (CanvasMouseMove2DEvent, self._on_mouse_move),
            (CanvasMouseRelease2DEvent, self._on_mouse_release),
        ):
            self._controller._outgoing_events.subscribe(
                event_type, handler, entity_id=self._canvas_id, owner_id=self._id
            )
        # Hold the camera still last, so a construction failure leaves it
        # free.  A runtime lock, not the camera models' ``enabled`` (which a
        # saved file records).
        self._controller._lock_camera_input(self._canvas_id, self._id)

    def _release_input(self) -> None:
        """Undo `_take_input`."""
        self._controller._outgoing_events.unsubscribe_all(self._id)
        self._controller._unlock_camera_input(self._canvas_id, self._id)

    # ------------------------------------------------------------------
    # Brush parameter accessors
    # ------------------------------------------------------------------

    @property
    def brush_value(self) -> int:
        """Scalar value written to every painted voxel."""
        return self._brush_value

    @brush_value.setter
    def brush_value(self, value: int) -> None:
        self._brush_value = int(value)

    @property
    def brush_radius_voxels(self) -> float:
        """Brush radius in voxel units."""
        return self._brush_radius

    @brush_radius_voxels.setter
    def brush_radius_voxels(self, value: float) -> None:
        self._brush_radius = float(value)

    # ------------------------------------------------------------------
    # Mouse event handlers (shared)
    # ------------------------------------------------------------------

    def _on_mouse_press(self, event: CanvasMousePress2DEvent) -> None:
        # A previous stroke may never have received its release (pointer
        # capture broken by focus loss).  Finalise it so its voxels are
        # preserved in history rather than silently overwritten.
        self._end_stroke()
        # The view or the transform may have changed since this controller
        # was made: a stroke that cannot be painted faithfully is not
        # started.
        refusal = self._controller.paint_refusal(self._visual_id)
        if refusal is not None:
            if refusal != self._last_refusal:
                self._last_refusal = refusal
                warnings.warn(f"Not painting: {refusal}.", UserWarning, stacklevel=2)
            return
        self._last_refusal = None
        # Label visuals discard background fragments so they never write to the
        # pick buffer when all-background.  Use a data-bounds check instead of
        # pick detection so a blank label array is still paintable.
        if not self._coord_within_data_bounds(event.world_coordinate):
            return
        self._active_stroke = ActiveStroke(
            visual_id=self._visual_id,
            data_store_id=self._data_store_id,
            gesture_id=event.gesture_id,
            dtype=self._store_dtype,
        )
        self._apply_brush(event.world_coordinate)

    def _coord_within_data_bounds(self, world_coord: np.ndarray) -> bool:
        """True if *world_coord* maps to a valid voxel in the data array."""
        scene_model = self._controller._model.scenes[self._scene_id]
        visual_model = next(v for v in scene_model.visuals if v.id == self._visual_id)
        voxel_coord = visual_model.transform.imap_coordinates(
            np.atleast_2d(world_coord)
        )[0]
        voxel = _nearest_voxel(voxel_coord)
        return all(0 <= int(voxel[i]) < self._data_shape[i] for i in range(len(voxel)))

    def _on_mouse_move(self, event: CanvasMouseMove2DEvent) -> None:
        if self._active_stroke is None:
            return
        # Ignore moves that belong to a different gesture than the active
        # stroke (guards against interleaved or spurious moves).
        if (
            self._active_stroke.gesture_id is not None
            and event.gesture_id != self._active_stroke.gesture_id
        ):
            return
        if not event.buttons:
            # The release never arrived (it happened outside the window, or
            # the window lost focus): this is a hover, not part of the stroke.
            self._end_stroke()
            return
        self._apply_brush(event.world_coordinate)

    def _on_mouse_release(self, event: CanvasMouseRelease2DEvent) -> None:
        if self._active_stroke is None:
            return
        self._apply_brush(event.world_coordinate)
        self._end_stroke()

    def _end_stroke(self) -> None:
        """Put the active stroke, if there is one, on the history."""
        self._brush_at = None
        if self._active_stroke is None:
            return
        command = self._active_stroke.finalise()
        self._active_stroke = None
        self._history.push(command)
        self._on_stroke_completed(command)

    # ------------------------------------------------------------------
    # Brush application
    # ------------------------------------------------------------------

    def _apply_brush(self, world_coord: np.ndarray) -> None:
        """Move the brush to *world_coord* and write the voxels it covers.

        Pointer moves are merged until the next frame, so they can be far
        apart: the brush runs in a line from where the stroke last was.
        """
        scene_model = self._controller._model.scenes[self._scene_id]
        visual_model = next(v for v in scene_model.visuals if v.id == self._visual_id)
        voxel_coord = visual_model.transform.imap_coordinates(
            np.atleast_2d(world_coord)
        )[0]
        voxel = _nearest_voxel(voxel_coord)
        sliced = np.delete(
            np.asarray(world_coord, dtype=np.float64),
            list(scene_model.dims.selection.displayed_axes),
        )
        start = voxel
        # After a change of slice the line would run through slices that
        # were never in view.
        if self._brush_at is not None and np.array_equal(self._brush_at[1], sliced):
            start = self._brush_at[0]
        if self._active_stroke is not None:
            self._brush_at = (voxel, sliced)
        voxel_indices = brush_voxels(start, voxel, self._brush_radius, self._data_shape)
        # The brush would reach across a clipping plane: write only the
        # voxels that are drawn.
        planes = plane_tuples(visual_model.clipping_planes)
        if planes and voxel_indices.shape[0]:
            voxel_indices = voxel_indices[
                kept_points(voxel_indices.astype(np.float64), planes)
            ]
        if voxel_indices.shape[0] == 0:
            return
        old_values = self._read_old_values(voxel_indices)
        new_values = np.full(
            voxel_indices.shape[0], self._brush_value, dtype=self._store_dtype
        )
        self._write_values(voxel_indices, new_values)
        if self._active_stroke is not None:
            self._active_stroke.record(voxel_indices, old_values, new_values)

    # ------------------------------------------------------------------
    # Undo / redo (shared)
    # ------------------------------------------------------------------

    def undo(self) -> None:
        """Undo the most recent stroke.

        Waits if the store has not yet delivered what the stroke painted
        over, and raises the store's error if it cannot; the stroke can then
        still be undone.
        """
        command = self._history.peek_undo()
        if command is None:
            return
        old_values = command.old_values
        self._history.undo()
        self._write_values(command.voxel_indices, old_values)

    def redo(self) -> None:
        """Redo the most recently undone stroke."""
        command = self._history.redo()
        if command is None:
            return
        self._write_values(command.voxel_indices, command.new_values)

    # ------------------------------------------------------------------
    # Saving (shared)
    # ------------------------------------------------------------------

    @property
    def is_saving(self) -> bool:
        """Whether paint is being written to the store now."""
        return False

    @property
    def last_save_error(self) -> Exception | None:
        """Why the latest save failed, or ``None`` if it did not."""
        return None

    async def wait_until_saved(self) -> None:
        """Wait for the saves that are running, if there are any.

        Raises
        ------
        Exception
            The store's error, if the last of them failed.
        """
        return None

    # ------------------------------------------------------------------
    # Teardown (shared)
    # ------------------------------------------------------------------

    def _teardown(self) -> None:
        """Release the pointer and the camera, and leave the viewer."""
        self._release_input()
        self._controller._paint_sessions.pop(self._id, None)

    def _viewer_closing(self) -> None:
        """Called by the viewer's ``close``: finish what must not be lost."""
        self._teardown()

    # ------------------------------------------------------------------
    # Abstract storage hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def _read_old_values(self, voxel_indices: np.ndarray) -> np.ndarray | PendingValues:
        """Return the current values of the voxels a brush is about to paint.

        Called on the GUI thread for every brush step, so it must not wait
        for a slow store: start the read and return `PendingValues`.

        Parameters
        ----------
        voxel_indices : np.ndarray
            ``(n, ndim)`` integer voxel indices, inside the data.

        Returns
        -------
        np.ndarray or PendingValues
            ``(n,)`` values in the store's dtype (``_store_dtype``).  They
            are recorded on the stroke, so undo can restore them.
        """
        ...

    @abstractmethod
    def _write_values(self, voxel_indices: np.ndarray, values: np.ndarray) -> None:
        """Write *values* to the voxels; synchronous and without IO.

        Called on the GUI thread for every brush step, and by undo and
        redo, so it must not block on disk or network.  Stage the writes
        and persist them in `commit` (or ``_on_stroke_completed``).

        Parameters
        ----------
        voxel_indices : np.ndarray
            ``(n, ndim)`` integer voxel indices, inside the data.
        values : np.ndarray
            ``(n,)`` values in the store's dtype.
        """
        ...

    @abstractmethod
    def _on_stroke_completed(self, command: PaintStrokeCommand) -> None:
        """Called after each stroke is finished and pushed to the history.

        Parameters
        ----------
        command : PaintStrokeCommand
            The finished stroke: every voxel it painted, with old and new
            values.
        """
        ...

    @abstractmethod
    def commit(self) -> None:
        """End the session, persisting all painted data.

        May return before the data is written; see `is_saving` and
        `wait_until_saved`.
        """
        ...

    @abstractmethod
    def abort(self) -> None:
        """End the session, discarding the session's paint.

        What can be discarded depends on the controller: see the subclass
        ``abort`` for its limits.
        """
        ...


def _nearest_voxel(voxel_coord: np.ndarray) -> np.ndarray:
    """The voxel a data position is in, by the rule the slice is chosen with."""
    return np.array([round_half_up(value) for value in voxel_coord], dtype=np.int64)
