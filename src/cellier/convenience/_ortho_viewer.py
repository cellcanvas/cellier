"""Four-panel orthoviewer convenience class wrapping CellierController.

An `OrthoViewer` manages a single controller with four pre-wired scenes
-- three orthogonal 2D slice panels (``xy``, ``xz``, ``yz``) and one 3D volume
panel (``vol``) -- all sharing the same world coordinate system.  Like
`Viewer` it launches empty; the ``add_*`` methods
register one data store and fan a visual out to every panel.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Callable, Literal, TypeVar
from uuid import UUID

from cellier.controller import CellierController
from cellier.convenience._controls_registry import ControlsRegistryMixin
from cellier.convenience._ortho_clipping import (
    ClippingLinkMode,
    OrthoClippingController,
)
from cellier.convenience._ortho_dims import OrthoDimsController
from cellier.convenience._ortho_planes import OrthoPlaneController
from cellier.convenience._render_settings import RenderSettingsMixin
from cellier.convenience._startup import (
    StartupState,
    on_viewer_ready,
    started_tracker,
)
from cellier.convenience.gui._controls_config import validate_controls
from cellier.events import CanvasAddedEvent
from cellier.events._bus import group_handles
from cellier.render._capture import write_png
from cellier.scene._background import viewer_background
from cellier.scene.dims import (
    AxisAlignedSelection,
    DimsManager,
    WorldAxesLike,
    world_coordinate_system,
)
from cellier.scene.scene import Scene
from cellier.visuals._canvas_overlay import DrawStatusOverlay

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from pathlib import Path

    import numpy as np

    from cellier._state import CameraState
    from cellier.clipping import (
        ClippingPlaneGizmoController,
        RenderPlaneGizmoController,
    )
    from cellier.convenience.gui._controls_config import Control
    from cellier.data._base_data_store import BaseDataStore
    from cellier.data.gaussian_splat import (
        GaussianSplatParquetStore,
        MultiscaleGaussianSplatMemoryStore,
    )
    from cellier.data.graph._graph_memory_store import GraphMemoryStore
    from cellier.data.image._image_memory_store import ImageMemoryStore
    from cellier.data.label._label_memory_store import LabelMemoryStore
    from cellier.data.lines._lines_memory_store import LinesMemoryStore
    from cellier.data.mesh import MultiscaleMeshStore
    from cellier.data.mesh._mesh_memory_store import MeshMemoryStore
    from cellier.data.points._points_memory_store import PointsMemoryStore
    from cellier.events import (
        BackstopCompleteEvent,
        LoadingProgress,
        ResliceProgressEvent,
        SubscriptionHandle,
    )
    from cellier.render._config import RenderManagerConfig
    from cellier.scene._background import BackgroundAppearance
    from cellier.transform import BaseTransform, WorldCoordinateSystem
    from cellier.visuals import ClippingPlane, RenderPlane
    from cellier.visuals._base_visual import VisualOutline
    from cellier.visuals._gaussian_splat import (
        GaussianSplatChannelAppearance,
        GaussianSplatHighlight,
        MultiscaleGaussianSplatAppearance,
        MultiscaleGaussianSplatRenderConfig,
        MultiscaleGaussianSplatVisual,
    )
    from cellier.visuals._graph_memory import (
        GraphAppearance,
        GraphVisual,
        TrailConfig,
    )
    from cellier.visuals._image import (
        MultiscaleImageAppearance,
        MultiscaleImageChannelAppearance,
        MultiscaleImageRenderConfig,
        MultiscaleImageSingleAppearance,
        MultiscaleImageVisual,
    )
    from cellier.visuals._image_memory import (
        ImageVisual,
        InMemoryImageAppearance,
        InMemoryImageChannelAppearance,
        InMemoryImageRenderConfig,
        InMemoryImageSingleAppearance,
    )
    from cellier.visuals._label_memory import (
        BaseLabelsAppearance,
        InMemoryLabelRenderConfig,
        LabelMemoryVisual,
    )
    from cellier.visuals._labels import (
        MultiscaleLabelRenderConfig,
        MultiscaleLabelsAppearance,
        MultiscaleLabelVisual,
    )
    from cellier.visuals._lines_memory import LinesMemoryAppearance, LinesVisual
    from cellier.visuals._loading import GeometryLodConfig, ProgressiveLoadingConfig
    from cellier.visuals._mesh_memory import (
        MeshAppearance,
        MeshSectionConfig,
        MeshVisual,
        MultiscaleMeshVisual,
    )
    from cellier.visuals._points_memory import PointsMarkerAppearance, PointsVisual

_T = TypeVar("_T", bound="BaseDataStore")


def _callback_ref(callback: Callable, weak: bool) -> Callable[[], Callable | None]:
    """A zero-argument getter for *callback*, weak when asked.

    The group subscriptions wrap the caller's callback in a closure, so the
    bus's own weak reference would hold the closure (collected at once)
    rather than the callback; the weak reference is taken here instead.
    """
    if not weak:
        return lambda: callback
    import weakref

    if getattr(callback, "__name__", None) == "<lambda>":
        raise ValueError("Cannot create a weak subscription to a lambda.")
    if hasattr(callback, "__self__"):
        return weakref.WeakMethod(callback)
    return weakref.ref(callback)


# Panel keys in display order. ``vol`` is the 3D panel; the rest are 2D slices.
_PANEL_KEYS: tuple[str, ...] = ("xy", "xz", "yz", "vol")

# The appearance-controls groups a fanned-out add records: one control drives
# the three 2D panels, another the 3D panel.  Key -> (panel keys, dock label
# format).  A setting such as a render mode or iso threshold only means
# something in 3D, and the 2D and 3D views often want different contrast, so
# the two are never linked.
_CONTROLS_GROUPS: dict[str, tuple[tuple[str, ...], str]] = {
    "2d": (("xy", "xz", "yz"), "{name} (2D views)"),
    "3d": (("vol",), "{name} (3D view)"),
}


def _copy(model):
    """A copy of *model*, so each panel's visual owns its appearance.

    A new model built from the same field values.  Not ``model_copy``: a
    shallow copy of an ``EventedModel`` shares its signal group, so every
    panel would hear every other panel's edits, and a deep copy of a
    ``Colormap`` loses its registered name.  Field values such as a
    ``Colormap`` are immutable and shared safely.  A plain dict (validated
    later by the visual model) is copied too.
    """
    if model is None:
        return None
    if isinstance(model, dict):
        return dict(model)
    return type(model)(
        **{name: getattr(model, name) for name in type(model).model_fields}
    )


def _copy_channels(channels):
    if channels is None:
        return None
    return {index: _copy(appearance) for index, appearance in channels.items()}


def _resolve_spatial_axes(
    axis_labels: tuple[str, ...],
    spatial_axes: tuple[str, ...] | tuple[int, ...] | None,
) -> tuple[int, int, int]:
    """Resolve the three spatial axis indices in ``(z, y, x)`` order.

    Defaults to the last three axes when *spatial_axes* is ``None``.  Otherwise
    accepts a length-3 tuple of axis names or indices.
    """
    ndim = len(axis_labels)
    if ndim < 3:
        raise ValueError(
            f"OrthoViewer requires at least 3 axes, got {ndim}: {axis_labels!r}"
        )

    if spatial_axes is None:
        return (ndim - 3, ndim - 2, ndim - 1)

    if len(spatial_axes) != 3:
        raise ValueError(
            f"spatial_axes must have exactly 3 entries, got {len(spatial_axes)}: "
            f"{spatial_axes!r}"
        )

    label_to_index = {label: i for i, label in enumerate(axis_labels)}
    resolved: list[int] = []
    for entry in spatial_axes:
        if isinstance(entry, str):
            if entry not in label_to_index:
                raise ValueError(
                    f"Unknown spatial axis name {entry!r}. "
                    f"Available: {list(axis_labels)}"
                )
            resolved.append(label_to_index[entry])
        else:
            index = int(entry)
            if not 0 <= index < ndim:
                raise ValueError(
                    f"spatial axis index {index} out of range for {ndim} axes."
                )
            resolved.append(index)

    if len(set(resolved)) != 3:
        raise ValueError(f"spatial_axes must be distinct, got {spatial_axes!r}")
    return (resolved[0], resolved[1], resolved[2])


class OrthoViewer(ControlsRegistryMixin, RenderSettingsMixin):
    """Four-panel orthoviewer wrapping a single CellierController.

    Creates a controller and four pre-wired scenes that share one world
    coordinate system: three orthogonal 2D slice panels (``xy``, ``xz``,
    ``yz``) and one 3D volume panel (``vol``).  No Qt objects are constructed
    here; build canvases with
    `cellier.convenience.gui.build_ortho_grid_widget` when ready.

    The three spatial axes (default: the last three axis labels, treated as
    ``z, y, x``) define the slice planes.  Any remaining axes are "extra" axes
    (e.g. channel or time).  By default every axis's slice position, thickness
    and slider override is mirrored across the four panels, so the
    panels share one world point.

    Every panel starts with a uniform black background; see
    `set_background`.

    Appearance controls come in two groups per added visual: one drives the
    three 2D panels together, the other the 3D panel.  An
    ``AppearanceControls()`` dock offers both, labelled ``"{name} (2D
    views)"`` and ``"{name} (3D view)"``.

    Clipping planes controls are not in the appearance docks.  A visual
    whose ``controls=`` list holds ``ClippingPlanesControl()`` is shown in the
    ``OrthoClippingControls()`` dock, which holds the link mode selector
    (see *link_clipping_planes*) and one clipping planes control per group
    of linked panels.

    Parameters
    ----------
    axes : WorldAxesLike
        The world axes in order: a ``WorldCoordinateSystem``, or a sequence of
        ``Axis`` objects and/or ``(name, axis_type)`` pairs.  Their number
        sets the dimensionality; at least 3 are required.  Axis types are
        stated, never inferred -- a 4-D ortho viewer over a channel stack is
        ``OrthoViewer([("c", "channel"), *spatial_axes("z", "y", "x")])``.
    spatial_axes : tuple[str, ...], tuple[int, ...], or None
        The three axes (names or indices, in ``z, y, x`` order) that form the
        orthogonal planes.  Defaults to the last three axes when ``None``.
    link_axes : bool
        When ``True`` (default), every axis's slice position, thickness and
        slider override is mirrored across the four panels.
    link_clipping_planes : {"all", "2d"} or None
        Which panels of one ``add_*`` call carry one tuple of clipping
        planes: all four (default), the three 2D panels (the 3D panel is
        independent), or none.  It applies to every dataset added, and is
        the starting `clipping_controller` ``mode``, which can be set
        later.
    render_config : RenderManagerConfig or None
        Render pipeline configuration passed through to the controller.
    gui : "qt", "anywidget", or "offscreen"
        Which GUI toolkit the canvases should target. ``"qt"`` (default)
        renders into Qt widgets; ``"anywidget"`` renders into notebook canvases
        for Jupyter / marimo; ``"offscreen"`` renders with no window at all,
        for headless capture via `screenshot`. Fixed at construction.
        ``"offscreen"`` orthoviewers have no embeddable widgets, so the grid
        builders reject them.
    draw_status_overlay : bool
        Whether every panel names, in its top-left corner, the visuals its
        view does not draw.  Default ``True``.  See
        `draw_status_overlay`.
    """

    # Clipping planes controls live in the ortho clipping widget, one per
    # link group, not in the appearance docks.
    _CLIPPING_DOCK_NODE = "OrthoClippingControls"

    def __init__(
        self,
        axes: WorldAxesLike,
        *,
        spatial_axes: tuple[str, ...] | tuple[int, ...] | None = None,
        link_axes: bool = True,
        link_clipping_planes: ClippingLinkMode = "all",
        render_config: RenderManagerConfig | None = None,
        gui: Literal["qt", "anywidget", "offscreen"] = "qt",
        draw_status_overlay: bool = True,
    ) -> None:
        self._controller = CellierController(render_config=render_config, gui=gui)
        self._draw_status_overlay = DrawStatusOverlay() if draw_status_overlay else None
        self._clipping_controller = OrthoClippingController(
            self._controller, link_clipping_planes
        )
        # Each panel's visual id -> every panel's copy of the same visual,
        # from one fanned-out add (``transform_interaction``).
        self._panel_copies: dict[UUID, tuple[UUID, ...]] = {}
        world = world_coordinate_system(axes)
        self._spatial_axes = _resolve_spatial_axes(world.axis_names(), spatial_axes)
        self._ndim = world.ndim
        self._extra_axes = {i for i in range(self._ndim) if i not in self._spatial_axes}
        self._scenes = self._build_scenes(world)
        self._dims_controller: OrthoDimsController | None = None
        self._plane_controller = self._build_plane_controller()
        # Per-visual controls configs, keyed by a representative visual id;
        # _visual_groups maps that id to the visuals one widget drives: the
        # three 2D panels, or the 3D panel (_CONTROLS_GROUPS).  Not
        # channel-specific: any fanned-out add_* records its groups here.
        self._init_controls_registry()
        # Callbacks fired once all panel scenes' startup data is on the GPU;
        # consumed by the launcher (see convenience._launch._init_view).
        self._ready_callbacks: list[Callable[[], None]] = []
        if link_axes:
            self._wire_axis_sync()
        if self._draw_status_overlay is not None:
            for scene in self._scenes.values():
                self._controller._outgoing_events.subscribe(
                    CanvasAddedEvent,
                    self._show_draw_status,
                    entity_id=scene.id,
                    weak=True,
                )

    @property
    def draw_status_overlay(self) -> DrawStatusOverlay | None:
        """The text overlay naming visuals a panel's view does not draw.

        On by default (``OrthoViewer(..., draw_status_overlay=True)``); every
        panel canvas shows it.  Under a rotation not about one view axis, a
        2D panel whose slice cuts an image at an angle draws nothing of it
        and lists it here.  Its fields are live.  ``None`` when the viewer
        was built without it.
        """
        return self._draw_status_overlay

    def _show_draw_status(self, event: CanvasAddedEvent) -> None:
        """Give a new panel canvas the draw-status overlay."""
        if self._draw_status_overlay is not None:
            self._controller.show_draw_status(
                event.canvas_id, self._draw_status_overlay
            )

    # ------------------------------------------------------------------
    # Scene construction
    # ------------------------------------------------------------------

    def _build_scenes(self, world: WorldCoordinateSystem) -> dict[str, Scene]:
        s0, s1, s2 = self._spatial_axes
        # displayed axes per panel; the remaining spatial axis is sliced.
        displayed_by_key: dict[str, tuple[int, ...]] = {
            "xy": (s1, s2),
            "xz": (s0, s2),
            "yz": (s0, s1),
            "vol": (s0, s1, s2),
        }
        scenes: dict[str, Scene] = {}
        for key in _PANEL_KEYS:
            displayed = displayed_by_key[key]
            render_modes = {"3d"} if key == "vol" else {"2d"}
            # Every axis gets a position, displayed ones included.
            slice_indices = dict.fromkeys(range(self._ndim), 0.0)
            scene = Scene(
                name=key,
                dims=DimsManager(
                    world_coordinate_system=world,
                    selection=AxisAlignedSelection(
                        displayed_axes=displayed,
                        slice_indices=slice_indices,
                    ),
                ),
                render_modes=render_modes,
                lighting="none",
                background=viewer_background(),
            )
            scenes[key] = self._controller.add_scene_model(scene)
        return scenes

    def _build_plane_controller(self) -> OrthoPlaneController:
        """The controller of the 3D panel's slice planes (mode ``None``)."""
        return OrthoPlaneController(
            self._controller,
            self._scenes,
            self._spatial_axes,
            dims_controller=lambda: (
                self._dims_controller if self.axis_sync_enabled else None
            ),
        )

    def _wire_axis_sync(self) -> None:
        """Mirror dims across the panels, xy first so it wins a disagreement."""
        self._dims_controller = OrthoDimsController(
            self._controller, [self._scenes[key] for key in _PANEL_KEYS]
        )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def controller(self) -> CellierController:
        """The underlying CellierController."""
        return self._controller

    @property
    def gui(self) -> str:
        """The GUI toolkit this viewer renders into.

        ``"qt"``, ``"anywidget"`` or ``"offscreen"`` (no window: for
        scripted screenshots and tests).
        """
        return self._controller._gui

    @property
    def scenes(self) -> dict[str, Scene]:
        """The four panel scenes keyed ``"xy"``, ``"xz"``, ``"yz"``, ``"vol"``."""
        return self._scenes

    def set_background(self, background: BackgroundAppearance) -> None:
        """Apply one background appearance to all four panels.

        Each panel is its own ``Scene`` and so owns its own background; use
        ``viewer.scenes["xy"].background`` to change just one.  A copy is
        given to each panel so that later edits to one panel's background do
        not leak into the others.

        Parameters
        ----------
        background : BackgroundAppearance
            The background appearance to apply to every panel.
        """
        for scene in self._scenes.values():
            scene.background = background.model_copy(deep=True)

    @property
    def startup_state(self) -> StartupState:
        """How far this viewer has got through starting up.

        Readable at any moment, with no callback, no event loop and no front
        end -- which is the point.  A blank viewer used to be undiagnosable
        from Python; now it can say whether it is waiting for the canvas to
        reach the browser, waiting for a first frame, loading data, or done.

        ``StartupState.IDLE`` until ``display``/``launch``/``show`` runs.
        """
        tracker = getattr(self, "_startup", None)
        return StartupState.IDLE if tracker is None else tracker.state

    @property
    def scene_startup_states(self) -> dict[str, StartupState]:
        """Each scene's startup state, keyed as this viewer keys its scenes.

        An aggregate hides which panel is stuck; this does not.
        """
        tracker = getattr(self, "_startup", None)
        return {} if tracker is None else tracker.scene_states

    def startup_report(self) -> str:
        """A one-line summary of startup progress, for a cell or a log line."""
        tracker = getattr(self, "_startup", None)
        if tracker is None:
            return "idle (not started)"
        return tracker.describe()

    # ------------------------------------------------------------------
    # Picking
    # ------------------------------------------------------------------

    def on_pick(
        self,
        canvas_id: UUID,
        event_type: type,
        callback: Callable[[Any], None],
        *,
        owner_id: UUID | None = None,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a visual of one kind is picked.

        Mirrors `CellierController.on_pick`; see it for the events,
        their timing and gating.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch, e.g. one of a panel scene's canvases.
        event_type : type
            One of `cellier.events.PICK_EVENT_TYPES`.
        callback : Callable
            Called with each pick event.
        owner_id : UUID or None
            Owner for bulk removal.  Defaults to *canvas_id*, so removing the
            canvas removes the subscription.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._controller.on_pick(
            canvas_id,
            event_type,
            callback,
            owner_id=canvas_id if owner_id is None else owner_id,
            weak=weak,
        )

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        """Remove one subscription made by an ``on_*`` method.

        The same as ``handle.unsubscribe()``.  Does nothing when the
        subscription was already removed.

        Parameters
        ----------
        handle : SubscriptionHandle
            The handle an ``on_*`` method returned.
        """
        handle.unsubscribe()

    def on_scene_ready(
        self, key: str, callback: Callable[[], None]
    ) -> SubscriptionHandle:
        """Fire *callback* when one scene's data is on the GPU.

        The per-scene counterpart of `on_ready`, which waits for *all*
        of them.  Fires once; immediately if that scene is already ready.

        Must be called after ``display``/``launch``, which is when the
        startup tracker exists.

        Parameters
        ----------
        key : str
            The scene key -- ``"scene"`` for a single-scene viewer, or the
            panel key (``"xy"``, ``"xz"``, ``"yz"``, ``"vol"``) for an
            ``OrthoViewer``.
        callback : Callable[[], None]
            Zero-argument callback.

        Returns
        -------
        SubscriptionHandle
            Active until *callback* fires; its ``unsubscribe()`` cancels the
            callback.  Already inactive when the scene was ready and
            *callback* ran before this returned.

        Raises
        ------
        RuntimeError
            If the viewer has not been started yet.
        """
        return started_tracker(self, "on_scene_ready").on_scene_ready(key, callback)

    def on_startup_progress(
        self, callback: Callable[[int, int], None]
    ) -> SubscriptionHandle:
        """Fire ``callback(scenes_ready, scenes_total)`` as scenes load.

        For a progress bar over a slow or remote dataset, where the gap
        between "shown" and "loaded" is long enough to need reporting.

        Must be called after ``display``/``show``/``launch``, which is when
        the startup tracker exists.  ``launch`` blocks until the window
        closes, so with it register from code that runs in the event loop.

        Parameters
        ----------
        callback : Callable[[int, int], None]
            Called with the number of scenes ready and the total.

        Returns
        -------
        SubscriptionHandle
            Active until its ``unsubscribe()`` is called.

        Raises
        ------
        RuntimeError
            If the viewer has not been started yet.
        """
        return started_tracker(self, "on_startup_progress").on_progress(callback)

    def on_startup_stalled(
        self, callback: Callable[[dict], None]
    ) -> SubscriptionHandle:
        """Fire ``callback({scene key: state})`` if startup does not finish.

        The signal that was missing entirely: startup could only ever report
        success, so a viewer that never finished looked exactly like one still
        working.  The payload names each unfinished scene and the state it
        stopped in, so the report can say *what* it was waiting for.

        Stalling is not an error -- slow remote data legitimately takes a
        while -- it is the cue that something is worth looking at.  The
        window is 30 s by default.  ``display(..., stall_timeout=)`` tunes it
        (``None`` turns the check off); ``run``, ``launch`` and ``show`` take
        no ``stall_timeout`` and always use the default.

        Must be called after ``display``/``show``/``launch``, which is when
        the startup tracker exists.

        Parameters
        ----------
        callback : Callable[[dict], None]
            Called with ``{scene key: StartupState}`` for every scene that
            has not finished.

        Returns
        -------
        SubscriptionHandle
            Active until its ``unsubscribe()`` is called.

        Raises
        ------
        RuntimeError
            If the viewer has not been started yet.
        """
        return started_tracker(self, "on_startup_stalled").on_stalled(callback)

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def screenshot(
        self,
        *,
        panel: str | None = None,
        size: tuple[int, int] | None = None,
        scale: float = 1.0,
        frames: int | Literal["converged"] = 1,
        save: str | Path | None = None,
        **capture_kwargs,
    ) -> np.ndarray:
        """Capture one panel, or all four as a 2x2 grid, as RGBA uint8.

        Each panel is rendered offscreen, so the result is reproducible and
        does not need a window.

        The capture shows the data **currently resident on the GPU** -- it does
        not reslice.  Capture from `on_ready` when a load may still be
        running.  A panel with **no canvas** renders empty, because slice
        requests are planned per canvas: give every panel a canvas (the grid
        builder does, and so does ``cellier.convenience.capture``) and let the reslice
        finish before capturing.

        Parameters
        ----------
        panel : str or None
            Which panel to capture: ``"xy"``, ``"xz"``, ``"yz"`` or ``"vol"``.
            With ``None`` (default) all four are captured and composited into
            a 2x2 grid laid out the way ``build_ortho_grid_widget`` arranges
            them -- XY and XZ on the top row, YZ and the 3D volume below.
        size : tuple[int, int] or None
            ``(width, height)`` **per panel**, before *scale*, so a grid
            capture comes back at twice this in each direction.  Defaults to
            each panel canvas's physical size, or ``(600, 600)`` when a panel
            has no canvas.  A grid capture requires one size for all four, so
            it falls back to ``(600, 600)`` unless the panels agree.
        scale : float
            Multiplier applied to *size*.
        frames : int or "converged"
            ``1`` (default) draws a single frame with temporal accumulation
            off.  ``"converged"`` draws the number of frames the accumulator
            needs to settle.  This matters more here than elsewhere: the
            ``vol`` panel has accumulation enabled while the three slice
            panels do not, so a fixed ``frames=N`` is right for one panel and
            wrong for three.
        save : str, Path, or None
            When given, also write the frame to this path as a PNG.
        **capture_kwargs
            Forwarded to the capture helper.

        Returns
        -------
        np.ndarray
            RGBA uint8 array: ``(height, width, 4)`` for one panel, or
            ``(2 * height, 2 * width, 4)`` for the grid.

        Raises
        ------
        ValueError
            If *panel* is not one of the four panel keys.

        Notes
        -----
        The grid composite is **canvases only**.  The Qt grid carries ``XY`` /
        ``XZ`` / ``YZ`` / ``3D`` labels above the panels; those are chrome and
        do not appear here.  Use
        `screenshot_window` for a picture with the
        labels and docks in it.
        """
        if panel is not None:
            if panel not in _PANEL_KEYS:
                raise ValueError(
                    f"Unknown panel {panel!r}. Expected one of {list(_PANEL_KEYS)}."
                )
            frame = self._screenshot_panel(
                panel, size=size, scale=scale, frames=frames, **capture_kwargs
            )
        else:
            frame = self._screenshot_grid(
                size=size, scale=scale, frames=frames, **capture_kwargs
            )
        if save is not None:
            write_png(save, frame)
        return frame

    def _screenshot_panel(
        self,
        panel: str,
        *,
        size: tuple[int, int] | None,
        scale: float,
        frames: int | Literal["converged"],
        **capture_kwargs,
    ) -> np.ndarray:
        """Capture a single panel through its canvas, or by fitting its scene."""
        scene_id = self._scenes[panel].id
        canvas_ids = self._controller.get_canvas_ids(scene_id)
        if canvas_ids:
            return self._controller.screenshot(
                canvas_ids[0], size=size, scale=scale, frames=frames, **capture_kwargs
            )
        return self._controller.screenshot_scene(
            scene_id, size=size, scale=scale, frames=frames, **capture_kwargs
        )

    def _screenshot_grid(
        self,
        *,
        size: tuple[int, int] | None,
        scale: float,
        frames: int | Literal["converged"],
        **capture_kwargs,
    ) -> np.ndarray:
        """Capture all four panels and tile them into the on-screen arrangement."""
        import numpy as np

        panel_size = size if size is not None else self._common_panel_size()
        frames_by_panel = {
            key: self._screenshot_panel(
                key,
                size=panel_size,
                scale=scale,
                frames=frames,
                **capture_kwargs,
            )
            for key in _PANEL_KEYS
        }
        # The arrangement ``build_ortho_grid_widget`` uses, so the composite
        # reads like the window rather than like an arbitrary tiling.
        top = np.hstack([frames_by_panel["xy"], frames_by_panel["xz"]])
        bottom = np.hstack([frames_by_panel["yz"], frames_by_panel["vol"]])
        return np.vstack([top, bottom])

    def _common_panel_size(self) -> tuple[int, int]:
        """Return one ``(width, height)`` all four panels can be captured at.

        A grid needs equal tiles, and the four canvases need not be the same
        size (a user can resize one Qt dock).  When they disagree -- or when
        some panel has no canvas at all -- there is no honest "current" size,
        so the capture default is used rather than silently stretching one
        panel to match another.
        """
        sizes = set()
        for key in _PANEL_KEYS:
            canvas_ids = self._controller.get_canvas_ids(self._scenes[key].id)
            if not canvas_ids:
                return (600, 600)
            view = self._controller.get_canvas_view(canvas_ids[0])
            sizes.add(tuple(int(v) for v in view.widget.get_physical_size()))
        if len(sizes) != 1:
            return (600, 600)
        return sizes.pop()

    # ------------------------------------------------------------------
    # Readiness
    # ------------------------------------------------------------------

    def on_ready(self, callback: Callable[[], None]) -> SubscriptionHandle:
        """Register a callback fired once *all* panels' startup data is on the GPU.

        The callback runs after the initial reslice triggered by
        `launch` / `show`
        has committed every visual across all four panel scenes.  Use it to
        hide a loading indicator, capture a screenshot, or enable controls once
        the first view is fully loaded.

        Fires once, on the first startup.  Register it before or after
        ``display``/``launch``/``show``: before startup has finished it
        waits, and after that it runs at once.  For one panel, use
        `on_scene_ready`.

        Parameters
        ----------
        callback : Callable[[], None]
            Zero-argument callback.

        Returns
        -------
        SubscriptionHandle
            Active until *callback* fires; its ``unsubscribe()`` cancels the
            callback.  Already inactive when startup had finished and
            *callback* ran before this returned.
        """
        return on_viewer_ready(self, callback)

    @property
    def spatial_axes(self) -> tuple[int, int, int]:
        """The three spatial axis indices in ``(z, y, x)`` order."""
        return self._spatial_axes

    @property
    def extra_axes(self) -> set[int]:
        """Indices of the non-spatial (extra) axes."""
        return set(self._extra_axes)

    @property
    def dims_controller(self) -> OrthoDimsController | None:
        """The controller mirroring dims across the panels, if linked."""
        return self._dims_controller

    @property
    def clipping_controller(self) -> OrthoClippingController:
        """The controller linking clipping planes across the panels.

        Its ``mode`` (``"all"``, ``"2d"`` or ``None``) says which panels of
        one ``add_*`` call carry one tuple of planes, and can be set at any
        time:

            ortho.clipping_controller.mode = "2d"
        """
        return self._clipping_controller

    @property
    def plane_controller(self) -> OrthoPlaneController:
        """The controller tying the 3D panel's render planes to the 2D panels.

        Its ``mode`` is ``None`` (the default: no link) or ``"slices"``:
        every image and labels visual of the 3D panel then carries three
        render planes, one per 2D panel, at that panel's slice position, and
        a 2D slider moves its plane:

            ortho.add_image_multiscale(
                store, single=MultiscaleImageSingleAppearance(render_mode="plane")
            )
            ortho.plane_controller.mode = "slices"

        The planes are drawn by the visuals that are in the ``"plane"``
        render mode.
        """
        return self._plane_controller

    @property
    def axis_sync_enabled(self) -> bool:
        """Whether dims edits are mirrored across the panels."""
        return self._dims_controller is not None and self._dims_controller.enabled

    @axis_sync_enabled.setter
    def axis_sync_enabled(self, value: bool) -> None:
        if self._dims_controller is None:
            if value:
                self._wire_axis_sync()
            return
        self._dims_controller.enabled = value

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_file(self, path: str | Path) -> None:
        """Serialize the orthoviewer model state to a JSON file.

        Captures the four scenes (dims, slice positions), visuals, data stores,
        canvases with their camera models, and the render pipeline
        configuration.  The live dims mirroring is *not* serialized -- the
        panels are saved in agreement -- and `from_file` re-establishes
        it.  The cameras are saved with their poses, which `from_file`
        restores; the ``gui`` toolkit is not saved.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        """
        self._controller.to_file(path)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        link_axes: bool = True,
        link_clipping_planes: ClippingLinkMode = "all",
        render_config: RenderManagerConfig | None = None,
        gui: Literal["qt", "anywidget", "offscreen"] = "qt",
    ) -> OrthoViewer:
        """Restore an ``OrthoViewer`` from a previously serialized file.

        The four panels are rebound by scene name (``xy``, ``xz``, ``yz``,
        ``vol``) and the spatial axes are recovered from the ``vol`` panel's
        displayed axes -- no extra metadata is stored.  Dims mirroring is
        re-established when *link_axes* is ``True``.

        The clipping plane links are rebuilt too.  The panel visuals of
        each dataset are found by name and type (``f"{name}_{key}"``, as
        `image_group` does; datasets of one name and type are paired
        in the order they were added) and linked as *link_clipping_planes*
        says.  The mode is not in the file.  A load does not rewrite what
        was saved: a file whose panels differ where the mode would link
        them (saved in ``"2d"`` with the 3D panel's planes moved, loaded
        with ``"all"``) is refused.

        Each panel camera starts at its saved pose, which ``launch`` /
        ``show`` / ``display`` keep with their default ``fit=None``.

        Parameters
        ----------
        path : str or Path
            Path to a JSON file written by `to_file`.
        link_axes : bool
            Re-establish the cross-panel dims mirroring.  Default ``True``.
        link_clipping_planes : {"all", "2d"} or None
            The clipping link mode; see `OrthoViewer`.  Pass the
            mode the viewer was saved in.
        render_config : RenderManagerConfig or None
            Override the serialized render pipeline configuration.
        gui : {"qt", "anywidget", "offscreen"}
            Toolkit to build the canvases with; the file does not record
            one.  The canvases are built during this call, so ``"qt"`` (the
            default) needs a ``QApplication`` first.

        Returns
        -------
        OrthoViewer

        Raises
        ------
        ValueError
            If the file does not contain exactly the four expected panels,
            or the panels of a dataset carry different clipping planes
            where *link_clipping_planes* links them.
        """
        controller = CellierController.from_file(
            path, render_config=render_config, gui=gui
        )
        scenes_by_name = {
            scene.name: scene for scene in controller._model.scenes.values()
        }
        expected = set(_PANEL_KEYS)
        if set(scenes_by_name) != expected or len(controller._model.scenes) != len(
            _PANEL_KEYS
        ):
            raise ValueError(
                "Expected exactly the four orthoviewer panels "
                f"{sorted(expected)} in the file, found "
                f"{sorted(scenes_by_name)}. Use CellierController.from_file "
                "directly for other models."
            )
        scenes = {key: scenes_by_name[key] for key in _PANEL_KEYS}
        vol_displayed = tuple(scenes["vol"].dims.selection.displayed_axes)
        ndim = len(scenes["vol"].dims.axis_labels)

        obj = object.__new__(cls)
        obj._controller = controller
        obj._scenes = scenes
        obj._spatial_axes = vol_displayed  # type: ignore[assignment]
        obj._ndim = ndim
        obj._extra_axes = {i for i in range(ndim) if i not in vol_displayed}
        obj._dims_controller = None
        obj._plane_controller = obj._build_plane_controller()
        obj._clipping_controller = OrthoClippingController(
            controller, link_clipping_planes
        )
        for name, visuals in obj._panel_groups():
            try:
                obj._clipping_controller.add_group(visuals, require_agreement=True)
            except ValueError:
                controller.close()
                raise ValueError(
                    f"The panels of {name!r} in {str(path)!r} do not carry the "
                    "same clipping planes, so they cannot be linked with "
                    f"link_clipping_planes={link_clipping_planes!r}.  Pass the "
                    "mode the viewer was saved in ('2d' or None)."
                ) from None
        obj._init_controls_registry()
        if link_axes:
            obj._wire_axis_sync()
        return obj

    def _panel_groups(self) -> list[tuple[str, dict[str, object]]]:
        """The panel visuals of each dataset, found by name and type.

        The rule of `image_group`: the panel visuals of one ``add_*``
        call are of one type and named ``f"{name}_{key}"``.  Datasets of one
        name and type are paired in scene order, which is the order they
        were added in.

        Returns
        -------
        list[tuple[str, dict[str, object]]]
            ``(name, {panel key: visual model})`` per dataset, in the order
            first met.  A dataset that has lost a panel has no entry for it.
        """
        groups: dict[tuple, dict[str, object]] = {}
        for key in _PANEL_KEYS:
            seen: dict[tuple, int] = {}
            for visual in self._scenes[key].visuals:
                name = str(visual.name)
                if not name.endswith(f"_{key}"):
                    continue
                ident = (name[: -len(key) - 1], type(visual))
                nth = seen.get(ident, 0)
                seen[ident] = nth + 1
                groups.setdefault((*ident, nth), {})[key] = visual
        return [(ident[0], visuals) for ident, visuals in groups.items()]

    # ------------------------------------------------------------------
    # Dims control
    # ------------------------------------------------------------------

    def center_slices(self) -> None:
        """Move the three spatial slice positions to the middle of the data.

        Reads the world-space extent of the loaded visuals and sets every
        panel's position on each spatial axis to its midpoint -- once, through
        the dims controller when the panels are linked.  Extra-axis positions
        are left unchanged.  Call after adding data.

        Raises
        ------
        ValueError
            If no visuals with known shapes have been added yet.
        """
        from cellier.convenience._geometry import axis_values_from_ortho

        ranges = axis_values_from_ortho(self)
        # A slice position is a float world coordinate, so the midpoint is
        # not rounded.  Every panel keeps a position for every axis, so the
        # displayed ones are centred too.
        midpoints = {
            axis: (ranges[axis].min + ranges[axis].max) / 2.0
            for axis in self._spatial_axes
            if axis in ranges
        }
        if not midpoints:
            return
        self.set_slice_positions(midpoints)

    def set_slice_positions(
        self, positions: Mapping[int, float], *, interactive: bool = False
    ) -> None:
        """Move the slice position of one or more world axes on every panel.

        Once, through the dims controller, when the panels are linked.  By
        default a **jump**: every visual loads in full at once.  With
        ``interactive=True``, or inside `dims_interaction`, it is a
        tick of a **scrub**; see ``CellierController.update_slice_indices``.

        Parameters
        ----------
        positions : Mapping[int, float]
            World axis index -> world position.  Other axes keep theirs.
        interactive : bool
            Whether the move is a tick of a scrub.
        """
        if self.axis_sync_enabled:
            self._dims_controller.set_slice_positions(
                positions, interactive=interactive
            )
            return
        for scene in self._scenes.values():
            self._controller.update_slice_indices(
                scene.id, positions, interactive=interactive
            )

    @contextmanager
    def dims_interaction(self) -> Generator[None, None, None]:
        """Scrub the dims of all four panels for the length of a ``with`` block.

        Every slice-position move inside the block is a scrub tick on every
        panel it changes, so a player loads coarse while it runs and in full
        when the block exits:

            with viewer.dims_interaction():
                for t in range(n_frames):
                    viewer.set_slice_positions({0: t})
        """
        with ExitStack() as stack:
            for scene in self._scenes.values():
                stack.enter_context(self._controller.dims_interaction(scene.id))
            yield

    @contextmanager
    def transform_interaction(
        self, visual: UUID | object | dict[str, object]
    ) -> Generator[None, None, None]:
        """Drag one visual's transform in every panel for a ``with`` block.

        Opens ``CellierController.transform_interaction`` on every panel's
        copy of the visual, so each panel plans coarse while the transform
        changes (when its view's moving setting is on) and in full when the
        block exits, and a tilted 2D panel switches onto the brick route with
        about a one-frame gap:

            with viewer.transform_interaction(visuals):
                for angle in angles:
                    for copy in visuals.values():
                        copy.transform = rotated(copy, angle)

        Parameters
        ----------
        visual : UUID, visual or dict[str, visual]
            Any panel's copy (or its id), or the dict a fanned-out ``add_*``
            returned.
        """
        if isinstance(visual, dict):
            visual = next(iter(visual.values()))
        visual_id = visual if isinstance(visual, UUID) else visual.id
        copies = self._panel_copies.get(visual_id, (visual_id,))
        with ExitStack() as stack:
            for copy_id in copies:
                if copy_id in self._controller._visual_to_scene:
                    stack.enter_context(self._controller.transform_interaction(copy_id))
            yield

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------

    def _panel_canvas(self, panel: str) -> UUID:
        """The canvas of one panel."""
        if panel not in _PANEL_KEYS:
            raise ValueError(
                f"Unknown panel {panel!r}. Expected one of {list(_PANEL_KEYS)}."
            )
        canvas_ids = self._controller.get_canvas_ids(self._scenes[panel].id)
        if not canvas_ids:
            raise ValueError(f"Panel {panel!r} has no canvas yet.")
        return canvas_ids[0]

    def get_camera_state(self, panel: str) -> CameraState:
        """Return a snapshot of one panel's camera.

        Parameters
        ----------
        panel : {"xy", "xz", "yz", "vol"}
            The panel.

        Raises
        ------
        ValueError
            If *panel* is not a panel key, or the panel has no canvas yet.
        """
        return self._controller.get_camera_state(self._panel_canvas(panel))

    def set_camera_state(
        self, panel: str, state: CameraState, *, interactive: bool = False
    ) -> None:
        """Move one panel's camera to *state*.

        The four cameras are independent.  By default a **jump**; with
        ``interactive=True``, or inside `camera_interaction`, a tick of
        a **motion**.  See ``CellierController.set_camera_state``.

        Parameters
        ----------
        panel : {"xy", "xz", "yz", "vol"}
            The panel.
        state : CameraState
            The state to apply; `get_camera_state` returns one.
        interactive : bool
            Whether the move is a tick of a motion.

        Raises
        ------
        ValueError
            If *panel* is not a panel key, the panel has no canvas yet,
            *state* is for the other kind of camera, or its
            ``controller_state`` is for the other kind of controller.
        """
        self._controller.set_camera_state(
            self._panel_canvas(panel), state, interactive=interactive
        )

    def fit_camera(
        self,
        panel: str | None = None,
        *,
        interactive: bool = False,
        only_visible_visuals: bool = False,
    ) -> None:
        """Fit a panel's camera, or every panel's, to its scene.

        Parameters
        ----------
        panel : {"xy", "xz", "yz", "vol"} or None
            The panel to fit.  ``None`` (default) fits all four.
        interactive : bool
            Whether the move is a tick of a camera motion instead of a jump.
        only_visible_visuals : bool
            Fit to the visuals that are shown only.  The far plane still keeps
            every visual in view.  Default ``False``: hidden visuals count.

        Raises
        ------
        ValueError
            If *panel* is not a panel key.
        """
        if panel is not None and panel not in _PANEL_KEYS:
            raise ValueError(
                f"Unknown panel {panel!r}. Expected one of {list(_PANEL_KEYS)}."
            )
        for key in _PANEL_KEYS if panel is None else (panel,):
            self._controller.fit_camera(
                self._scenes[key].id,
                interactive=interactive,
                only_visible_visuals=only_visible_visuals,
            )

    @contextmanager
    def camera_interaction(self, panel: str) -> Generator[None, None, None]:
        """Move one panel's camera as one motion for a ``with`` block.

        Parameters
        ----------
        panel : {"xy", "xz", "yz", "vol"}
            The panel whose camera moves.

        Raises
        ------
        ValueError
            If *panel* is not a panel key, or the panel has no canvas yet.
        """
        with self._controller.camera_interaction(self._panel_canvas(panel)):
            yield

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_data_store(self, data: _T | UUID) -> _T:
        if isinstance(data, UUID):
            return self._controller.get_data_store(data)  # type: ignore[return-value]
        return data

    def _fan_out(self, add_one) -> dict[str, object]:
        """Call *add_one(key, scene)* for every panel and collect the results.

        The panels' visuals read one store and share its data coordinate
        system, so one tuple of clipping planes means the same cut in each
        of them, and each panel reduces it with its own displayed axes.
        They are registered with `clipping_controller`, which links
        them as its mode says.
        """
        visuals = {key: add_one(key, scene) for key, scene in self._scenes.items()}
        copies = tuple(visual.id for visual in visuals.values())
        for visual_id in copies:
            self._panel_copies[visual_id] = copies
        self._clipping_controller.add_group(visuals)
        self._plane_controller.add_visual(visuals["vol"])
        return visuals

    # ------------------------------------------------------------------
    # Visual add methods (one data store, one visual per panel)
    # ------------------------------------------------------------------

    def add_image(
        self,
        data: ImageMemoryStore | UUID,
        appearance: InMemoryImageAppearance | None = None,
        name: str = "image",
        controls: list[Control] | None = None,
        *,
        single: InMemoryImageSingleAppearance | None = None,
        channel_axis: int | None = None,
        composite: bool = False,
        channels: dict[int, InMemoryImageChannelAppearance] | None = None,
        max_channels: int = 4,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
        transform: BaseTransform | None = None,
        render_config: InMemoryImageRenderConfig | None = None,
    ) -> dict[str, ImageVisual]:
        """Add an in-memory image to every panel from a single data store.

        Each panel gets its own visual model with its own copy of the
        appearances.  `set_image_composite`,
        `update_image_single_field` and
        `update_image_channel_field` set all four panels at once.  The
        image controls instead drive the 2D panels and the 3D panel
        separately, so the two can differ.  A composited axis cannot be one
        of the spatial axes, since some panel always displays it.

        Parameters
        ----------
        data : ImageMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : InMemoryImageAppearance or None
            Shared by both modes.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The image's fields are chosen
            with ``ImageControl(fields=[...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        single : single appearance or None
            Single mode's appearance.  ``None`` uses the defaults.
        channel_axis : int or None
            The data axis a composite draws channels along; it must map to a
            world axis.  ``None`` (default) gives an image with no channels.
        composite : bool
            Start in composite mode.  Requires *channel_axis*.
        channels : dict[int, channel appearance] or None
            Composite mode's per-channel appearances.
        max_channels : int
            The most channels the visual may hold.  Default 4.
        outline : VisualOutline or None
            Screen-space outline assignment.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the ``"plane"`` render mode draws the data on, in
            the scene's world coordinates
            (``RenderPlane.from_point_normal(viewer.scene.dims.
            world_coordinate_system, ...)``).  Ignored in every other
            render mode.  They can be changed later with
            ``controller.set_render_planes``.  Default none.
            Given to the 3D panel's visual only: the 2D panels show
            their slices.  Replaced by the slice planes while
            ``plane_controller.mode`` is ``"slices"``.
        transform : BaseTransform or None
            The ``data -> world`` transform, shared by every panel's visual.
            ``None`` (default) is the identity.
        render_config : InMemoryImageRenderConfig or None
            The GPU configuration of the brick route, which draws a tilted
            2D view of the image.  ``None`` uses the defaults.

        Returns
        -------
        dict[str, ImageVisual]
            The per-panel visuals keyed ``"xy"``, ``"xz"``, ``"yz"``, ``"vol"``.
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "image", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_image(
                store,
                scene.id,
                _copy(appearance),
                f"{name}_{key}",
                single=_copy(single),
                channel_axis=channel_axis,
                composite=composite,
                channels=_copy_channels(channels),
                max_channels=max_channels,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                clipping_planes=clipping_planes,
                render_planes=render_planes if key == "vol" else (),
                transform=transform,
                render_config=render_config,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_labels(
        self,
        data: LabelMemoryStore | UUID,
        appearance: BaseLabelsAppearance | None = None,
        name: str = "labels",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        outline_selected_labels: dict[int, int] | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
        render_config: InMemoryLabelRenderConfig | None = None,
    ) -> dict[str, LabelMemoryVisual]:
        """Add an in-memory label image to every panel from one data store.

        Parameters
        ----------
        data : LabelMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : BaseLabelsAppearance or None
            Appearance parameters.
            Defaults to ``InMemoryLabelsAppearance()`` when ``None``.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        outline_selected_labels : dict[int, int] or None
            Maps a label value to the palette slot the selection layer draws
            it in.  ``None`` (default) selects no label, so an outlined
            labels visual shows boundaries only.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the ``"plane"`` render mode draws the data on, in
            the scene's world coordinates
            (``RenderPlane.from_point_normal(viewer.scene.dims.
            world_coordinate_system, ...)``).  Ignored in every other
            render mode.  They can be changed later with
            ``controller.set_render_planes``.  Default none.
            Given to the 3D panel's visual only: the 2D panels show
            their slices.  Replaced by the slice planes while
            ``plane_controller.mode`` is ``"slices"``.

        render_config : InMemoryLabelRenderConfig or None
            The GPU configuration of the brick route, which draws a tilted
            2D view of the labels.  ``None`` uses the defaults.

        Returns
        -------
        dict[str, LabelMemoryVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "labels", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_labels(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                transform,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                outline_selected_labels=outline_selected_labels,
                clipping_planes=clipping_planes,
                render_planes=render_planes if key == "vol" else (),
                render_config=render_config,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_mesh(
        self,
        data: MeshMemoryStore | UUID,
        appearance: MeshAppearance,
        name: str = "mesh",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        section: MeshSectionConfig | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> dict[str, MeshVisual]:
        """Add a mesh to every panel from a single data store.

        Parameters
        ----------
        data : MeshMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : MeshFlatAppearance or MeshPhongAppearance
            Appearance parameters.  When passing a dict, include the
            ``appearance_type`` key (``"flat"`` or ``"phong"``).
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        section : MeshSectionConfig or None
            How the mesh is drawn in a 2D view: the outline and fill of its
            cross-section, and whether the cut is the slice plane
            (``mode="cut"``) or the scene's slab (``mode="slab"``).
            ``None`` (default) is an outline and a fill of the cut.  Each
            panel's visual gets its own copy.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        dict[str, MeshVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "mesh", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_mesh(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                transform,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                section=None if section is None else section.model_copy(),
                clipping_planes=clipping_planes,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_multiscale_mesh(
        self,
        data: MultiscaleMeshStore | UUID,
        appearance: MeshAppearance,
        name: str = "mesh",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        section: MeshSectionConfig | None = None,
        lod: GeometryLodConfig | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> dict[str, MultiscaleMeshVisual]:
        """Add a mesh with levels of detail to every panel, from one store.

        Each panel keeps two levels loaded, the finest and one coarse level.
        The three 2D panels draw the cross-section of the level; the 3D
        panel draws the surface.  A dims scrub loads the coarse level only
        until it ends, and the 3D panel draws the coarse level while its
        camera moves.

        Parameters
        ----------
        data : MultiscaleMeshStore or UUID
            The mesh's levels, finest first, or the UUID of an
            already-registered store.
        appearance : MeshFlatAppearance or MeshPhongAppearance
            Appearance parameters, shared by both levels.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment; see `add_mesh`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion; see
            `add_mesh`.
        section : MeshSectionConfig or None
            How the mesh is drawn in a 2D view; see `add_mesh`.  Each
            panel's visual gets its own copy.
        lod : GeometryLodConfig or None
            Which coarse level is kept (the coarsest by default), what a
            dims scrub loads and draws, and what a moving camera draws.  The
            same for every panel; change it later with
            `set_lod_config`.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        dict[str, MultiscaleMeshVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "multiscale_mesh", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_multiscale_mesh(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                transform,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                section=None if section is None else section.model_copy(),
                lod=lod,
                clipping_planes=clipping_planes,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_points(
        self,
        data: PointsMemoryStore | UUID,
        appearance: PointsMarkerAppearance | None = None,
        name: str = "points",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> dict[str, PointsVisual]:
        """Add a points visual to every panel from a single data store.

        Parameters
        ----------
        data : PointsMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : PointsMarkerAppearance or None
            Appearance parameters.
            Defaults to ``PointsMarkerAppearance()`` when ``None``.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        dict[str, PointsVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "points", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_points(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                transform,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                clipping_planes=clipping_planes,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_gaussian_splat_multiscale(
        self,
        data: MultiscaleGaussianSplatMemoryStore | GaussianSplatParquetStore | UUID,
        channels: dict[int, GaussianSplatChannelAppearance],
        appearance: MultiscaleGaussianSplatAppearance | None = None,
        name: str = "multiscale_gaussian_splat",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        *,
        highlight: GaussianSplatHighlight | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_config: MultiscaleGaussianSplatRenderConfig | None = None,
    ) -> dict[str, MultiscaleGaussianSplatVisual]:
        """Add localizations to every panel from a single data store.

        With the default ``depth_projection="full"`` each 2D panel adds up
        every depth, so the spatial sliders do not change what the 2D panels
        draw of them.  Pass ``MultiscaleGaussianSplatAppearance(
        depth_projection="slab")`` for panels that draw the scene's slab.
        The sliders of sliced axes always apply.

        Each panel has GPU memory of its own, up to
        ``render_config.gpu_budget_bytes``.

        Parameters
        ----------
        data : MultiscaleGaussianSplatMemoryStore, GaussianSplatParquetStore or UUID
            Backing data store or the UUID of an already-registered store.
        channels : dict[int, GaussianSplatChannelAppearance]
            How each channel is drawn, by its number in the store.  A channel
            left out is not drawn or loaded.  Each panel gets copies.
        appearance : MultiscaleGaussianSplatAppearance or None
            Shared by the channels; each panel gets a copy.  Defaults to
            ``MultiscaleGaussianSplatAppearance()`` when ``None``.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``GaussianSplatControl([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``ClippingPlanesControl()`` is drawn in the
            ``OrthoClippingControls()`` dock.  ``None`` (default) or an empty
            list shows none.
        highlight : GaussianSplatHighlight or None
            Localizations set apart by where they are.  Default none.
        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's data coordinates: the visual is
            drawn only on the kept side of every enabled plane.  Build them
            from ``data.data_coordinate_systems[0]``.  They can be changed
            later by assigning ``visual.clipping_planes``.  Default none.
        render_config : MultiscaleGaussianSplatRenderConfig or None
            GPU budget and loading.  Defaults to
            ``MultiscaleGaussianSplatRenderConfig()`` when ``None``.

        Returns
        -------
        dict[str, MultiscaleGaussianSplatVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "multiscale_gaussian_splat", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_gaussian_splat_multiscale(
                store,
                scene.id,
                _copy_channels(channels),
                _copy(appearance),
                f"{name}_{key}",
                highlight=highlight,
                transform=transform,
                clipping_planes=clipping_planes,
                render_config=render_config,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_graph(
        self,
        data: GraphMemoryStore | UUID,
        appearance: GraphAppearance | None = None,
        name: str = "graph",
        transform: BaseTransform | None = None,
        trail: dict[int, TrailConfig] | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> dict[str, GraphVisual]:
        """Add a spatial-graph visual to every panel from a single data store.

        Parameters
        ----------
        data : GraphMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : GraphAppearance or None
            Appearance parameters. Defaults
            to ``GraphAppearance()`` when ``None``.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform. Falls back to the store's own transform,
            then to identity.
        trail : dict[int, TrailConfig] or None
            Axis index -> window configuration, applied to every panel.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        dict[str, GraphVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "graph", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_graph(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                transform,
                trail,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                clipping_planes=clipping_planes,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_lines(
        self,
        data: LinesMemoryStore | UUID,
        appearance: LinesMemoryAppearance | None = None,
        name: str = "lines",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> dict[str, LinesVisual]:
        """Add a lines visual to every panel from a single data store.

        Parameters
        ----------
        data : LinesMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : LinesMemoryAppearance or None
            Appearance parameters.
            Defaults to ``LinesMemoryAppearance()`` when ``None``.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        dict[str, LinesVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "lines", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_lines(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                transform,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                clipping_planes=clipping_planes,
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_image_multiscale(
        self,
        data: BaseDataStore | UUID,
        appearance: MultiscaleImageAppearance | None = None,
        name: str = "image",
        render_config: MultiscaleImageRenderConfig | None = None,
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        *,
        single: MultiscaleImageSingleAppearance | None = None,
        channel_axis: int | None = None,
        composite: bool = False,
        channels: dict[int, MultiscaleImageChannelAppearance] | None = None,
        max_channels: int = 4,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
    ) -> dict[str, MultiscaleImageVisual]:
        """Add a multiscale image to every panel from a single data store.

        See `add_image` for the modes and the group methods.

        Parameters
        ----------
        data : BaseDataStore or UUID
            Backing multiscale store or UUID of an already-registered store.
        appearance : MultiscaleImageAppearance or None
            Shared by both modes.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        render_config : MultiscaleImageRenderConfig or None
            GPU cache configuration.  Uses defaults when ``None``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The image's fields are chosen
            with ``ImageControl(fields=[...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        single : single appearance or None
            Single mode's appearance.  ``None`` uses the defaults.
        channel_axis : int or None
            The data axis a composite draws channels along; it must map to a
            world axis.  ``None`` (default) gives an image with no channels.
        composite : bool
            Start in composite mode.  Requires *channel_axis*.
        channels : dict[int, channel appearance] or None
            Composite mode's per-channel appearances.
        max_channels : int
            The most channels the visual may hold.  Default 4.
        outline : VisualOutline or None
            Screen-space outline assignment.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the ``"plane"`` render mode draws the data on, in
            the scene's world coordinates
            (``RenderPlane.from_point_normal(viewer.scene.dims.
            world_coordinate_system, ...)``).  Ignored in every other
            render mode.  They can be changed later with
            ``controller.set_render_planes``.  Default none.
            Given to the 3D panel's visual only: the 2D panels show
            their slices.  Replaced by the slice planes while
            ``plane_controller.mode`` is ``"slices"``.

        Returns
        -------
        dict[str, MultiscaleImageVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "multiscale_image", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_image_multiscale(
                store,
                scene.id,
                _copy(appearance),
                f"{name}_{key}",
                render_config,
                transform,
                single=_copy(single),
                channel_axis=channel_axis,
                composite=composite,
                channels=_copy_channels(channels),
                max_channels=max_channels,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                clipping_planes=clipping_planes,
                render_planes=render_planes if key == "vol" else (),
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    def add_labels_multiscale(
        self,
        data: BaseDataStore | UUID,
        appearance: MultiscaleLabelsAppearance | None = None,
        name: str = "labels",
        render_config: MultiscaleLabelRenderConfig | None = None,
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        outline_selected_labels: dict[int, int] | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
    ) -> dict[str, MultiscaleLabelVisual]:
        """Add a multiscale label image to every panel from one data store.

        Parameters
        ----------
        data : BaseDataStore or UUID
            Backing multiscale label store or UUID of an already-registered store.
        appearance : MultiscaleLabelsAppearance or None
            Appearance parameters.  Defaults to ``MultiscaleLabelsAppearance()``
            when ``None``, one per panel.
        name : str
            Base label; each panel's visual is named ``f"{name}_{key}"``.
        render_config : MultiscaleLabelRenderConfig or None
            LOD and rendering configuration.  Uses defaults when ``None``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual: a list of control models,
            drawn in the order of the list.  The visual's fields are chosen
            with ``FieldControls([...])``.
            The list is used for two groups of controls: one drives the
            three 2D panels' visuals together, the other the 3D panel's.
            ``RenderPlanesControl()`` is drawn for the 3D group only, and
            ``ClippingPlanesControl()`` in the ``OrthoClippingControls()``
            dock.  ``None`` (default) or an empty list shows none.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        outline_selected_labels : dict[int, int] or None
            Maps a label value to the palette slot the selection layer draws
            it in.  ``None`` (default) selects no label, so an outlined
            labels visual shows boundaries only.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the ``"plane"`` render mode draws the data on, in
            the scene's world coordinates
            (``RenderPlane.from_point_normal(viewer.scene.dims.
            world_coordinate_system, ...)``).  Ignored in every other
            render mode.  They can be changed later with
            ``controller.set_render_planes``.  Default none.
            Given to the 3D panel's visual only: the 2D panels show
            their slices.  Replaced by the slice planes while
            ``plane_controller.mode`` is ``"slices"``.

        Returns
        -------
        dict[str, MultiscaleLabelVisual]
        """
        store = self._resolve_data_store(data)
        controls = validate_controls(controls, "multiscale_labels", name)
        self._check_controls_docks(controls, name)
        visuals = self._fan_out(
            lambda key, scene: self._controller.add_labels_multiscale(
                store,
                scene.id,
                appearance,
                f"{name}_{key}",
                render_config,
                transform,
                outline=outline,
                ambient_occlusion=ambient_occlusion,
                outline_selected_labels=outline_selected_labels,
                clipping_planes=clipping_planes,
                render_planes=render_planes if key == "vol" else (),
            )
        )
        self._record_controls(visuals, controls, name)
        return visuals

    # ------------------------------------------------------------------
    # Image group methods (mode and settings mirrored across the panels)
    #
    # These set all four panels at once and are for scripts.  The image
    # controls do not use them: each drives its own group (the 2D panels or
    # the 3D panel) through the bus.
    # ------------------------------------------------------------------

    def image_group(self, visual: object) -> list[UUID]:
        """The four panel siblings of an image added with ``add_image*``.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's visual (or its id), or the dict ``add_image*``
            returned.

        Returns
        -------
        list[UUID]
            The sibling visual ids, in panel order.

        Raises
        ------
        KeyError
            If *visual* is not a panel image of this viewer.
        """
        if isinstance(visual, dict):
            return [v.id for v in visual.values()]
        visual_id = getattr(visual, "id", visual)
        model = self._controller.get_visual_model(visual_id)
        base = str(model.name).rsplit("_", 1)[0]
        group = []
        for key in _PANEL_KEYS:
            for candidate in self._scenes[key].visuals:
                if candidate.name == f"{base}_{key}" and type(candidate) is type(model):
                    group.append(candidate.id)
        if visual_id not in group:
            raise KeyError(f"{visual_id} is not a panel image of this OrthoViewer.")
        return group

    # ------------------------------------------------------------------
    # Progressive loading (multiscale visuals), over a panel group
    # ------------------------------------------------------------------

    def loading_progress(self, visual: object) -> LoadingProgress | None:
        """How far a multiscale visual's four panels have loaded, summed.

        Mirrors `CellierController.loading_progress` over the panel
        group: counts are added and the completion flags hold only when they
        hold for every panel.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's multiscale visual; see `image_group`.

        Returns
        -------
        LoadingProgress or None
            ``None`` while no panel has been planned.
        """
        from cellier.gui._loading import sum_progress

        progress = [
            self._controller.loading_progress(vid) for vid in self.image_group(visual)
        ]
        return sum_progress(p for p in progress if p is not None)

    def on_reslice_progress(
        self,
        visual: object,
        callback: Callable[[ResliceProgressEvent], None],
        *,
        owner_id: UUID | None = None,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired as a multiscale visual's panels load.

        Mirrors `CellierController.on_reslice_progress` over the panel
        group.  The callback gets each panel's event with ``progress``
        replaced by the group sum (`loading_progress`); ``visual_id``
        and ``scene_id`` name the panel whose change triggered it.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's multiscale visual; see `image_group`.
        callback : Callable
            Called with a ``ResliceProgressEvent``.
        owner_id : UUID or None
            Owner for ``controller.unsubscribe_owner``.  Defaults to each
            panel visual's id, so removing a panel's visual removes its
            subscription.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            One handle for the subscriptions on every panel: its
            ``unsubscribe()`` removes them all, and it reads as active while
            any panel's is left.  With ``weak=True`` it goes inactive at the
            first event after *callback* is garbage-collected.
        """
        group = self.image_group(visual)
        callback_ref = _callback_ref(callback, weak)
        handles: list[SubscriptionHandle] = []

        def _on_progress(event: ResliceProgressEvent) -> None:
            target = callback_ref()
            if target is None:
                # A collected weak callback: drop every panel's subscription,
                # as the bus does for a weak subscription of its own.
                group_handles(handles).unsubscribe()
                return
            total = self.loading_progress(group[0])
            target(event._replace(progress=total) if total is not None else event)

        handles.extend(
            self._controller.on_reslice_progress(
                vid, _on_progress, owner_id=vid if owner_id is None else owner_id
            )
            for vid in group
        )
        return group_handles(handles)

    def on_backstop_complete(
        self,
        visual: object,
        callback: Callable[[BackstopCompleteEvent], None],
        *,
        owner_id: UUID | None = None,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when every panel's backstop is in.

        Mirrors `CellierController.on_backstop_complete` over the
        panel group: fires on the panel event that completes the group, with
        that panel's event.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's multiscale visual; see `image_group`.
        callback : Callable
            Called with a ``BackstopCompleteEvent``.
        owner_id : UUID or None
            Owner for ``controller.unsubscribe_owner``.  Defaults to each
            panel visual's id.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            One handle for the subscriptions on every panel: its
            ``unsubscribe()`` removes them all, and it reads as active while
            any panel's is left.  With ``weak=True`` it goes inactive at the
            first event after *callback* is garbage-collected.
        """
        group = self.image_group(visual)
        callback_ref = _callback_ref(callback, weak)
        handles: list[SubscriptionHandle] = []

        def _on_backstop(event: BackstopCompleteEvent) -> None:
            target = callback_ref()
            if target is None:
                group_handles(handles).unsubscribe()
                return
            progress = [self._controller.loading_progress(vid) for vid in group]
            if all(p is not None and p.backstop_complete for p in progress):
                target(event)

        handles.extend(
            self._controller.on_backstop_complete(
                vid, _on_backstop, owner_id=vid if owner_id is None else owner_id
            )
            for vid in group
        )
        return group_handles(handles)

    def set_loading(self, visual: object, **fields: Any) -> ProgressiveLoadingConfig:
        """Change how every panel of a multiscale visual loads.

        Mirrors `CellierController.set_loading_config`, applied to each
        panel.  The merged config is validated before any panel changes, so
        an invalid combination raises and changes nothing.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's multiscale visual; see `image_group`.
        **fields :
            ``ProgressiveLoadingConfig`` fields, e.g. ``backstop_extent="view"``.

        Returns
        -------
        ProgressiveLoadingConfig
            The first panel's config after the call.
        """
        group = self.image_group(visual)
        # The first write validates; the rest cannot fail differently, since
        # the panels are kept equal.
        result = self._controller.set_loading_config(group[0], **fields)
        for vid in group[1:]:
            self._controller.set_loading_config(vid, **fields)
        return result

    def set_lod_config(self, visual: object, **fields: Any) -> GeometryLodConfig:
        """Change the level-of-detail settings of every panel of a mesh.

        Mirrors `CellierController.set_lod_config`, applied to each
        panel.  The merged config is validated before any panel changes, so
        an invalid value raises and changes nothing.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's multiscale mesh, or the dict
            `add_multiscale_mesh` returned.
        **fields :
            ``GeometryLodConfig`` fields, e.g. ``camera_motion="full"``.
            ``coarse_level`` cannot be changed.

        Returns
        -------
        GeometryLodConfig
            The first panel's config after the call.
        """
        group = self.image_group(visual)
        # The first write validates; the rest cannot fail differently, since
        # the panels are kept equal.
        result = self._controller.set_lod_config(group[0], **fields)
        for vid in group[1:]:
            self._controller.set_lod_config(vid, **fields)
        return result

    def add_clipping_plane_gizmo(
        self, visual: object, plane: ClippingPlane | UUID
    ) -> ClippingPlaneGizmoController:
        """Put a gizmo on one clipping plane of a visual, in the 3D panel.

        Dragging the gizmo moves and tilts the plane.  The 2D panels follow
        when the panels' planes are linked (``clipping_controller.mode``
        ``"all"``, the default).  Mirrors
        `CellierController.add_clipping_plane_gizmo`: the 3D panel
        has one gizmo at a time.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's visual, or the dict an ``add_*`` method returned.
        plane : ClippingPlane or UUID
            One of the 3D panel's visual's ``clipping_planes``, or its
            ``id``.  With the mode ``"2d"`` or ``None`` the 3D panel has its
            own planes, and a plane of a 2D panel only is not one of them.

        Returns
        -------
        ClippingPlaneGizmoController
            The session.  ``close()`` ends it.

        Raises
        ------
        KeyError
            If the 3D panel's visual has no plane with that id.
        ValueError
            If the 3D panel has no canvas yet, or the plane has a component
            on an axis the 3D panel does not show.
        """
        group = self.image_group(visual)
        return self._controller.add_clipping_plane_gizmo(
            group[_PANEL_KEYS.index("vol")],
            self._panel_canvas("vol"),
            getattr(plane, "id", plane),
        )

    def add_render_plane_gizmo(
        self, visual: object, plane: RenderPlane | UUID
    ) -> RenderPlaneGizmoController:
        """Put a gizmo on one render plane of a visual, in the 3D panel.

        Dragging the gizmo moves, turns and resizes the plane.  Mirrors
        `CellierController.add_render_plane_gizmo`: the 3D panel has
        one gizmo at a time, clipping planes included.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's visual, or the dict an ``add_*`` method returned.
        plane : RenderPlane or UUID
            One of the 3D panel's visual's ``render_planes``, or its ``id``.

        Returns
        -------
        RenderPlaneGizmoController
            The session.  ``close()`` ends it.

        Raises
        ------
        KeyError
            If the 3D panel's visual has no render plane with that id.
        ValueError
            If ``plane_controller.mode`` is ``"slices"`` (the slice planes
            follow the 2D sliders and have no gizmo), the 3D panel has no
            canvas yet, or its visual is not in the ``"plane"`` render mode.
        """
        if self._plane_controller.mode == "slices":
            raise ValueError(
                "The 3D panel's render planes are slice planes "
                '(plane_controller.mode is "slices"): they follow the 2D '
                "views' sliders and have no gizmo.  Set "
                "plane_controller.mode = None to edit them freely."
            )
        group = self.image_group(visual)
        return self._controller.add_render_plane_gizmo(
            group[_PANEL_KEYS.index("vol")],
            self._panel_canvas("vol"),
            getattr(plane, "id", plane),
        )

    def remove_plane_gizmo(self) -> None:
        """Close the 3D panel's plane gizmo, of either kind; nothing if none."""
        self._controller.remove_plane_gizmo(self._panel_canvas("vol"))

    def _render_planes_target(self, visual_ids: Sequence[UUID]) -> object | None:
        """What a dock's render planes control edits, and where its gizmo is.

        Asked by the layout walk when it builds the control.  Only the 3D
        panel draws render planes, so the control of the 2D views' group is
        not built (``None``), and the 3D view's edits the 3D panel's visual
        alone.  In ``plane_controller.mode`` ``"slices"`` the control is
        disabled with the reason: the planes follow the sliders.
        """
        from cellier.convenience.layout._shared import RenderPlanesTarget

        vol_scene_id = self._scenes["vol"].id
        vol_ids = [
            visual_id
            for visual_id in visual_ids
            if self._controller.get_visual_scene_id(visual_id) == vol_scene_id
        ]
        if not vol_ids:
            return None
        planes = self._plane_controller
        controller = self._controller

        def blocked() -> str:
            return planes.blocked_reason() or controller.render_planes_blocked(
                vol_ids[0]
            )

        canvases = controller.get_canvas_ids(vol_scene_id)
        return RenderPlanesTarget(
            vol_ids,
            canvases[0] if canvases else None,
            blocked,
            # A bound method is held weakly: the control can go away.
            planes.mode_changed.connect,
        )

    def _clipping_gizmo_target(
        self, visual_ids: Sequence[UUID]
    ) -> tuple[UUID, UUID] | None:
        """Where a dock's clipping planes control draws its gizmo.

        Asked by the ortho clipping widget when it builds a control.

        Parameters
        ----------
        visual_ids : Sequence[UUID]
            The visuals the control edits: a group of panel siblings.

        Returns
        -------
        tuple[UUID, UUID] or None
            The 3D panel's visual of the group and the 3D panel's canvas.
            ``None``, for a control with no gizmo toggle, when the group
            has no visual in the 3D panel.

        Raises
        ------
        ValueError
            If the 3D panel has no canvas yet.
        """
        vol_scene_id = self._scenes["vol"].id
        for visual_id in visual_ids:
            if self._controller.get_visual_scene_id(visual_id) == vol_scene_id:
                return visual_id, self._panel_canvas("vol")
        return None

    def set_image_composite(self, visual: object, composite: bool) -> None:
        """Switch every panel's image between single and composite mode.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's visual; see `image_group`.
        composite : bool
            ``True`` for composite mode.
        """
        self._controller.set_image_composite_group(self.image_group(visual), composite)

    def update_image_single_field(self, visual: object, field: str, value) -> None:
        """Set one single-mode field on every panel's image.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's visual; see `image_group`.
        field : str
            Field name on ``single``.
        value :
            New value.
        """
        self._controller.update_single_group_field(
            self.image_group(visual), field, value
        )

    def update_image_channel_field(
        self, visual: object, channel_index: int, field: str, value
    ) -> None:
        """Set one channel field on every panel's image.

        Parameters
        ----------
        visual : UUID, visual model, or dict
            Any panel's visual; see `image_group`.
        channel_index : int
            The channel.
        field : str
            Field name on the channel appearance.
        value :
            New value.
        """
        self._controller.update_channel_group_field(
            self.image_group(visual), channel_index, field, value
        )

    def _record_controls(
        self,
        visuals: dict[str, object],
        controls: list[Control] | None,
        name: str,
    ) -> None:
        """Record a controls list for a fanned-out add, as two groups.

        One group holds the three 2D panels' visuals and one the 3D panel's
        (`_CONTROLS_GROUPS`), both with the same list, so one widget
        drives the 2D views together and another the 3D view.  Each is
        labelled for the dock's selector, e.g. ``"image (2D views)"``.

        The appearance docks resolve this record through
        ``appearance_targets``, which offers a group only when one of its
        items draws there: ``RenderPlanesControl()`` draws for the 3D group
        alone, and ``ClippingPlanesControl()`` puts the dataset in the
        ``OrthoClippingControls()`` widget, with one control per link
        group, and not in those docks.
        """
        for keys, label in _CONTROLS_GROUPS.values():
            self._store_controls(
                [visuals[key].id for key in keys],
                controls,
                label=label.format(name=name),
            )
