"""Single-scene convenience viewer wrapping CellierController."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Literal, TypeVar
from uuid import UUID

from cellier.controller import CellierController
from cellier.convenience._controls_registry import ControlsRegistryMixin
from cellier.convenience._render_settings import RenderSettingsMixin
from cellier.convenience._startup import (
    StartupState,
    on_viewer_ready,
    started_tracker,
)
from cellier.convenience.gui._controls_config import validate_controls
from cellier.events import CanvasAddedEvent
from cellier.render._capture import write_png
from cellier.scene._background import viewer_background
from cellier.scene.dims import (
    WorldAxesLike,
    resolve_displayed_axes,
    world_coordinate_system,
)
from cellier.visuals._canvas_overlay import CanvasOverlay, DrawStatusOverlay
from cellier.visuals._scene_overlay import SceneOverlay

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from pathlib import Path

    import numpy as np
    from PySide6.QtWidgets import QWidget

    from cellier._state import CameraState
    from cellier.clipping import (
        ClippingPlaneGizmoController,
        RenderPlaneGizmoController,
    )
    from cellier.convenience.gui._controls_config import Control
    from cellier.data._base_data_store import BaseDataStore
    from cellier.data.gaussian_splat import (
        GaussianSplatMemoryStore,
        GaussianSplatParquetStore,
        MultiscaleGaussianSplatMemoryStore,
    )
    from cellier.data.graph._graph_memory_store import GraphMemoryStore
    from cellier.data.image._image_memory_store import ImageMemoryStore
    from cellier.data.label._label_memory_store import LabelMemoryStore
    from cellier.data.lines._lines_memory_store import LinesMemoryStore
    from cellier.data.mesh._mesh_memory_store import MeshMemoryStore
    from cellier.data.mesh._mesh_multiscale_store import MultiscaleMeshStore
    from cellier.data.points._points_memory_store import PointsMemoryStore
    from cellier.events import (
        BackstopCompleteEvent,
        LoadingProgress,
        ResliceProgressEvent,
        SubscriptionHandle,
    )
    from cellier.render._config import RenderManagerConfig
    from cellier.scene._background import BackgroundAppearance
    from cellier.scene.scene import Scene
    from cellier.transform import AffineTransform, AxisRef, BaseTransform
    from cellier.visuals import ClippingPlane, RenderPlane
    from cellier.visuals._base_visual import VisualOutline
    from cellier.visuals._gaussian_splat import (
        GaussianSplatChannelAppearance,
        GaussianSplatHighlight,
        MultiscaleGaussianSplatAppearance,
        MultiscaleGaussianSplatRenderConfig,
        MultiscaleGaussianSplatVisual,
    )
    from cellier.visuals._gaussian_splat_memory import (
        GaussianSplatVisual,
        InMemoryGaussianSplatAppearance,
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
        OutlineMode,
    )
    from cellier.visuals._labels import (
        MultiscaleLabelRenderConfig,
        MultiscaleLabelsAppearance,
        MultiscaleLabelVisual,
    )
    from cellier.visuals._lines_memory import LinesMemoryAppearance, LinesVisual
    from cellier.visuals._loading import GeometryLodConfig, ProgressiveLoadingConfig
    from cellier.visuals._masked_image import (
        MaskedImageAppearance,
        MaskedImageRenderConfig,
        MaskedImageSingleAppearance,
        MaskedImageVisual,
    )
    from cellier.visuals._mesh_memory import (
        MeshAppearance,
        MeshSectionConfig,
        MeshVisual,
        MultiscaleMeshVisual,
    )
    from cellier.visuals._points_memory import PointsMarkerAppearance, PointsVisual

_T = TypeVar("_T", bound="BaseDataStore")


def _visual_id(visual: object) -> UUID:
    """A visual model's id, or *visual* itself when it is already an id."""
    return getattr(visual, "id", visual)


class Viewer(ControlsRegistryMixin, RenderSettingsMixin):
    """Single-scene viewer wrapping a CellierController.

    Creates a controller and a single scene pre-wired and ready to receive
    data and visuals. No Qt objects are constructed here; call
    `add_canvas` when you are ready to attach a render surface.

    Parameters
    ----------
    axes : WorldAxesLike
        The world axes in order: a ``WorldCoordinateSystem``, or a sequence of
        ``Axis`` objects and/or ``(name, axis_type)`` pairs.  Their number
        determines the dimensionality of the scene.  Axis types are stated,
        never inferred from the name -- ``spatial_axes("z", "y", "x")`` is the
        shorthand for an all-spatial world, and a mixed one spells the rest
        out:

            Viewer(
                [("t", "time"), *spatial_axes("z", "y", "x")],
                displayed_axes=("y", "x"),
            )
    displayed_axes : tuple of str or UUID
        The axes the scene displays first, in display order.  Required.  Two
        entries start the viewer in 2D and three start it in 3D:

            Viewer(spatial_axes("x", "y", "z"), displayed_axes=("x", "y"))

        Each entry is an axis name or an axis id (``Axis.id``); an axis whose
        name another axis shares is given by id.  Any axis can be displayed,
        whatever its type.  The 2D/3D toggle starts from these axes and
        returns to the last set shown in each mode.
    render_modes : set[str] or None
        Which rendering modes the scene (and its visuals) should support.
        Defaults to ``{"2d", "3d"}`` when ``None``.
    render_config : RenderManagerConfig or None
        Render pipeline configuration passed through to the controller.
        Uses controller defaults when ``None``.
    gui : "qt", "anywidget", or "offscreen"
        Which GUI toolkit the canvas should target. ``"qt"`` (default) renders
        into a Qt widget; ``"anywidget"`` renders into a notebook canvas for
        Jupyter / marimo; ``"offscreen"`` renders with no window at all, for
        headless capture via `screenshot`. Fixed at construction.
        ``"offscreen"`` viewers have no embeddable widget, so the layout
        builders (``build_canvas_widget``, ``launch``, ``show``, ``display``)
        reject them.
    lighting : "none" or "default"
        Lights in the scene.  ``"default"`` adds an ambient and a
        directional light, which a mesh with ``MeshPhongAppearance`` needs
        (without lights it renders black).  ``"none"`` (default) adds none.
    draw_status_overlay : bool
        Whether every canvas names, in its top-left corner, the visuals its
        view does not draw and why in one word -- a 2D view whose slice cuts
        a rotated image at an angle, say.  Default ``True``.  See
        `draw_status_overlay`.
    """

    def __init__(
        self,
        axes: WorldAxesLike,
        *,
        displayed_axes: Sequence[AxisRef],
        render_modes: set[str] | None = None,
        render_config: RenderManagerConfig | None = None,
        gui: Literal["qt", "anywidget", "offscreen"] = "qt",
        lighting: Literal["none", "default"] = "none",
        draw_status_overlay: bool = True,
    ) -> None:
        # Built before the scene so the first canvas finds it.
        self._draw_status_overlay = DrawStatusOverlay() if draw_status_overlay else None
        resolved_render_modes = (
            render_modes if render_modes is not None else {"2d", "3d"}
        )
        self._controller = CellierController(render_config=render_config, gui=gui)
        self._scene = self._controller.add_scene(
            name="main",
            displayed_axes=displayed_axes,
            coordinate_system=world_coordinate_system(axes),
            render_modes=resolved_render_modes,
            background=viewer_background(),
            lighting=lighting,
        )
        # Callbacks fired once the scene's startup data is on the GPU; consumed
        # by the launcher (see convenience._launch._init_view).
        self._ready_callbacks: list[Callable[[], None]] = []
        # Controls configs recorded by the add_* methods, read by the layout
        # docks; kept current as visuals are removed.
        self._init_controls_registry()
        self._init_overlays()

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
    def scene(self) -> Scene:
        """The single scene managed by this viewer."""
        return self._scene

    @property
    def background(self) -> BackgroundAppearance:
        """Appearance of the background drawn behind the scene's visuals.

        Uniform black by default (a scene built directly with ``add_scene``
        keeps the gray gradient of ``BackgroundAppearance``).  Mutate its
        fields to update the canvas at runtime:

            viewer.background.color = (1.0, 1.0, 1.0, 1.0)
            viewer.background.mode = "vertical_gradient"

        Assigning a whole new ``BackgroundAppearance`` works too.
        """
        return self._scene.background

    @background.setter
    def background(self, value: BackgroundAppearance) -> None:
        self._scene.background = value

    # ------------------------------------------------------------------
    # Overlays
    # ------------------------------------------------------------------

    def _init_overlays(self) -> None:
        """Start holding canvas overlays requested before a canvas exists.

        A convenience viewer builds its canvas late -- in ``add_canvas`` or
        the layout builders -- so a canvas overlay added first is kept here
        and attached to the first canvas when ``CanvasAddedEvent`` announces
        it.  The subscription is weak so a dropped viewer is not kept alive
        by a controller that outlives it.
        """
        self._pending_canvas_overlays: list[CanvasOverlay] = []
        self._controller._outgoing_events.subscribe(
            CanvasAddedEvent,
            self._attach_pending_canvas_overlays,
            entity_id=self._scene.id,
            weak=True,
        )

    @property
    def draw_status_overlay(self) -> DrawStatusOverlay | None:
        """The text overlay naming visuals a canvas's view does not draw.

        On by default (``Viewer(..., draw_status_overlay=True)``); every
        canvas of this viewer shows it.  Its fields are live: set ``visible``
        to hide it, or change its colour and size.  It lists the visuals
        whose `CellierController.draw_status` is not drawable -- a 2D
        view that cuts a rotated image at an angle, say.  ``None`` when the
        viewer was built without it.  It is not one of `overlays`.
        """
        return self._draw_status_overlay

    @property
    def overlays(self) -> tuple[CanvasOverlay | SceneOverlay, ...]:
        """Every overlay on this viewer, scene overlays first.

        Scene overlays in add order, then the canvas overlays of each canvas
        in creation order, then any canvas overlay still waiting for a canvas.
        """
        canvas_overlays = [
            overlay
            for canvas_id in self.canvases
            for overlay in self._scene.canvases[canvas_id].overlays
        ]
        return (
            *self._scene.overlays,
            *canvas_overlays,
            *self._pending_canvas_overlays,
        )

    def add_scene_overlay(self, overlay: SceneOverlay) -> SceneOverlay:
        """Add a world-space overlay to this viewer's scene.

        A scene overlay is drawn in the scene's world by the scene camera and
        follows the scene's contents -- see
        `add_scene_overlay`.
        Its fields are live afterwards:

            box = viewer.add_scene_overlay(SceneBoundingBox(name="box"))
            box.appearance.color = (1.0, 0.0, 0.0, 1.0)
            box.visible = False

        Parameters
        ----------
        overlay : SceneOverlay
            The overlay model, e.g. a `SceneBoundingBox`.

        Returns
        -------
        SceneOverlay
            The same model.

        Raises
        ------
        TypeError
            If *overlay* is not a scene overlay.
        """
        if not isinstance(overlay, SceneOverlay):
            raise TypeError(
                f"add_scene_overlay takes a SceneOverlay, got "
                f"{type(overlay).__name__}.  Canvas overlays go through "
                "add_canvas_overlay."
            )
        self._controller.add_scene_overlay(self._scene.id, overlay)
        self._controls_changed.emit()
        return overlay

    def add_canvas_overlay(self, overlay: CanvasOverlay) -> CanvasOverlay:
        """Add a screen-space overlay to this viewer's canvas.

        Attached to the viewer's first canvas.  Before any canvas exists --
        the usual case, since ``launch`` / ``show`` / ``display`` build it --
        the overlay is held and attached as soon as the canvas is created.
        Its fields are live once attached.

        Parameters
        ----------
        overlay : CanvasOverlay
            The overlay model, e.g. a `CenteredAxes2D`.

        Returns
        -------
        CanvasOverlay
            The same model.

        Raises
        ------
        TypeError
            If *overlay* is not a canvas overlay.
        """
        if not isinstance(overlay, CanvasOverlay):
            raise TypeError(
                f"add_canvas_overlay takes a CanvasOverlay, got "
                f"{type(overlay).__name__}.  Scene overlays go through "
                "add_scene_overlay."
            )
        canvases = self.canvases
        if canvases:
            self._controller.add_canvas_overlay(canvases[0], overlay)
        else:
            self._pending_canvas_overlays.append(overlay)
        self._controls_changed.emit()
        return overlay

    def remove_overlay(self, overlay: CanvasOverlay | SceneOverlay | UUID) -> None:
        """Remove an overlay of either category.

        Parameters
        ----------
        overlay : CanvasOverlay, SceneOverlay or UUID
            The overlay model, or its id.

        Raises
        ------
        KeyError
            If the overlay is not on this viewer.
        """
        overlay_id = overlay if isinstance(overlay, UUID) else overlay.id
        pending = [o for o in self._pending_canvas_overlays if o.id == overlay_id]
        if pending:
            self._pending_canvas_overlays = [
                o for o in self._pending_canvas_overlays if o.id != overlay_id
            ]
        else:
            if not any(o.id == overlay_id for o in self.overlays):
                raise KeyError(f"No overlay with id={overlay_id!r} on this viewer.")
            self._controller.remove_overlay(overlay_id)
        self._controls_changed.emit()

    def _attach_pending_canvas_overlays(self, event: CanvasAddedEvent) -> None:
        """Attach the held canvas overlays to the viewer's first canvas.

        Every canvas also gets the draw-status overlay, when it is on.
        """
        if self._draw_status_overlay is not None:
            self._controller.show_draw_status(
                event.canvas_id, self._draw_status_overlay
            )
        if not self._pending_canvas_overlays:
            return
        pending, self._pending_canvas_overlays = self._pending_canvas_overlays, []
        for overlay in pending:
            self._controller.add_canvas_overlay(event.canvas_id, overlay)
        # The overlays were already listed while pending, but a dock built
        # against them before the canvas existed may want to rebuild.
        self._controls_changed.emit()

    # ------------------------------------------------------------------
    # Readiness
    # ------------------------------------------------------------------

    def on_ready(self, callback: Callable[[], None]) -> SubscriptionHandle:
        """Register a callback fired once the scene's startup data is on the GPU.

        The callback runs after the initial reslice triggered by
        `launch` / `show`
        has committed all visuals (in-memory, multiscale, multichannel, and
        geometry) to the GPU.  Use it to hide a loading indicator, capture a
        screenshot, or enable controls once the first view is fully loaded.

        Fires once, on the first startup.  Register it before or after
        ``display``/``launch``/``show``: before startup has finished it
        waits, and after that it runs at once.  For one scene, use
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
            The canvas to watch, e.g. one of ``viewer.canvases``.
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

    # ------------------------------------------------------------------
    # Progressive loading (multiscale visuals)
    # ------------------------------------------------------------------

    def loading_progress(self, visual: object) -> LoadingProgress | None:
        """How far a multiscale visual's data has loaded.

        Mirrors `CellierController.loading_progress`.

        Parameters
        ----------
        visual : visual model or UUID
            A multiscale image or labels visual.

        Returns
        -------
        LoadingProgress or None
            ``None`` for a visual that is not multiscale, or not planned yet.
        """
        return self._controller.loading_progress(_visual_id(visual))

    def on_reslice_progress(
        self,
        visual: object,
        callback: Callable[[ResliceProgressEvent], None],
        *,
        owner_id: UUID | None = None,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired as a multiscale visual's data loads.

        Mirrors `CellierController.on_reslice_progress`.

        Parameters
        ----------
        visual : visual model or UUID
            A multiscale image or labels visual.
        callback : Callable
            Called with each ``ResliceProgressEvent``.
        owner_id : UUID or None
            Owner for ``controller.unsubscribe_owner``.  Defaults to the
            visual's id, so removing the visual removes the subscription.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        visual_id = _visual_id(visual)
        return self._controller.on_reslice_progress(
            visual_id,
            callback,
            owner_id=visual_id if owner_id is None else owner_id,
            weak=weak,
        )

    def on_backstop_complete(
        self,
        visual: object,
        callback: Callable[[BackstopCompleteEvent], None],
        *,
        owner_id: UUID | None = None,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a multiscale visual's backstop is in.

        Mirrors `CellierController.on_backstop_complete`.

        Parameters
        ----------
        visual : visual model or UUID
            A multiscale image or labels visual.
        callback : Callable
            Called with each ``BackstopCompleteEvent``.
        owner_id : UUID or None
            Owner for ``controller.unsubscribe_owner``.  Defaults to the
            visual's id, so removing the visual removes the subscription.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        visual_id = _visual_id(visual)
        return self._controller.on_backstop_complete(
            visual_id,
            callback,
            owner_id=visual_id if owner_id is None else owner_id,
            weak=weak,
        )

    def set_loading(self, visual: object, **fields: Any) -> ProgressiveLoadingConfig:
        """Change how a multiscale visual loads, while it is shown.

        Mirrors `CellierController.set_loading_config`: *fields* are
        merged into the visual's ``render_config.loading`` and applied at
        once.  An invalid combination raises and changes nothing.

        Parameters
        ----------
        visual : visual model or UUID
            A multiscale image or labels visual.
        **fields :
            ``ProgressiveLoadingConfig`` fields, e.g. ``backstop_extent="view"``.

        Returns
        -------
        ProgressiveLoadingConfig
            The visual's config after the call.
        """
        return self._controller.set_loading_config(_visual_id(visual), **fields)

    def set_lod_config(self, visual: object, **fields: Any) -> GeometryLodConfig:
        """Change the level-of-detail settings of a multiscale mesh.

        Mirrors `CellierController.set_lod_config`.  ``dims_drag_draw``
        and ``camera_motion`` choose among the levels already loaded and
        apply in the next frame; ``dims_drag`` decides what the next dims
        scrub loads.

        Parameters
        ----------
        visual : visual model or UUID
            A multiscale mesh visual.
        **fields :
            ``GeometryLodConfig`` fields, e.g. ``camera_motion="full"``.
            ``coarse_level`` cannot be changed.

        Returns
        -------
        GeometryLodConfig
            The visual's config after the call.
        """
        return self._controller.set_lod_config(_visual_id(visual), **fields)

    def add_clipping_plane_gizmo(
        self,
        visual: object,
        plane: ClippingPlane | UUID,
        *,
        canvas: UUID | None = None,
    ) -> ClippingPlaneGizmoController:
        """Put a gizmo on one clipping plane of a visual, in the 3D view.

        Dragging the gizmo moves and tilts the plane.  Mirrors
        `CellierController.add_clipping_plane_gizmo`: a canvas has
        one gizmo at a time, and the gizmo closes itself when its plane or
        its visual is removed or the view leaves 3D.

        Parameters
        ----------
        visual : visual model or UUID
            The visual the plane belongs to.
        plane : ClippingPlane or UUID
            One of ``visual.clipping_planes``, or its ``id``.
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) is the viewer's
            single canvas.

        Returns
        -------
        ClippingPlaneGizmoController
            The session.  ``close()`` ends it.

        Raises
        ------
        KeyError
            If the visual has no plane with that id.
        ValueError
            If the view is in 2D, the plane has a component on an axis the
            view does not show, or *canvas* is omitted while the viewer
            does not have exactly one canvas.
        """
        return self._controller.add_clipping_plane_gizmo(
            _visual_id(visual), self._camera_canvas(canvas), getattr(plane, "id", plane)
        )

    def add_render_plane_gizmo(
        self,
        visual: object,
        plane: RenderPlane | UUID,
        *,
        canvas: UUID | None = None,
    ) -> RenderPlaneGizmoController:
        """Put a gizmo on one render plane of a visual, in the 3D view.

        Dragging the gizmo moves and turns the plane, and its two in-plane
        scale handles resize it (an axis with an unbounded side has none).
        Mirrors `CellierController.add_render_plane_gizmo`: a canvas
        has one gizmo at a time, clipping planes included, and the gizmo
        closes itself when its plane or its visual is removed, the visual
        leaves the ``"plane"`` render mode or the view leaves 3D.

        Parameters
        ----------
        visual : visual model or UUID
            The visual the plane belongs to, in the ``"plane"`` render mode.
        plane : RenderPlane or UUID
            One of ``visual.render_planes``, or its ``id``.
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) is the viewer's
            single canvas.

        Returns
        -------
        RenderPlaneGizmoController
            The session.  ``close()`` ends it.

        Raises
        ------
        KeyError
            If the visual has no render plane with that id.
        ValueError
            If the view is in 2D, the visual is not in plane mode, the
            plane's axes are not the displayed ones, or *canvas* is omitted
            while the viewer does not have exactly one canvas.
        """
        return self._controller.add_render_plane_gizmo(
            _visual_id(visual), self._camera_canvas(canvas), getattr(plane, "id", plane)
        )

    def remove_plane_gizmo(self, *, canvas: UUID | None = None) -> None:
        """Close a canvas's plane gizmo, of either kind; nothing if it has none.

        Parameters
        ----------
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) is the viewer's
            single canvas.
        """
        self._controller.remove_plane_gizmo(self._camera_canvas(canvas))

    def _clipping_gizmo_target(
        self, visual_ids: Sequence[UUID]
    ) -> tuple[UUID, UUID] | None:
        """Where a dock's clipping planes control draws its gizmo.

        Asked by the layout walk when it builds the control, and not again:
        a canvas added afterwards neither adds nor removes the toggle.

        Parameters
        ----------
        visual_ids : Sequence[UUID]
            The visuals the control edits (one, on a ``Viewer``).

        Returns
        -------
        tuple[UUID, UUID] or None
            ``(visual_id, canvas_id)`` when the viewer has exactly one
            canvas.  ``None``, for a control with no gizmo toggle, when it
            has several (the viewer does not choose between them: call
            `add_clipping_plane_gizmo` with ``canvas=``) or when the
            scene is never shown in 3D.

        Raises
        ------
        ValueError
            If the viewer has no canvas yet.
        """
        if "3d" not in self._scene.render_modes:
            return None
        canvas_ids = self.canvases
        if not canvas_ids:
            raise ValueError(
                "This viewer has no canvas to draw a clipping plane gizmo in.  "
                "Build the canvas before the clipping planes control."
            )
        if len(canvas_ids) > 1:
            return None
        return visual_ids[0], canvas_ids[0]

    def _render_planes_target(self, visual_ids: Sequence[UUID]) -> object:
        """What a dock's render planes control edits, and where its gizmo is.

        Asked by the layout walk when it builds the control.  The control
        edits the visuals it is given.  Its rows have a gizmo toggle when
        the viewer has exactly one canvas, as for the clipping planes
        control (`_clipping_gizmo_target`).
        """
        from cellier.convenience.layout._shared import RenderPlanesTarget

        canvas_ids = self.canvases if "3d" in self._scene.render_modes else ()
        return RenderPlanesTarget(
            list(visual_ids), canvas_ids[0] if len(canvas_ids) == 1 else None
        )

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    @property
    def canvases(self) -> tuple[UUID, ...]:
        """IDs of the canvases attached to this viewer's scene, in creation order.

        Empty until `add_canvas` (or a layout builder) has run.  A viewer
        with no canvas is still capturable -- see `screenshot`.
        """
        return tuple(self._controller.get_canvas_ids(self._scene.id))

    def screenshot(
        self,
        *,
        canvas: UUID | None = None,
        size: tuple[int, int] | None = None,
        scale: float = 1.0,
        frames: int | Literal["converged"] = 1,
        save: str | Path | None = None,
        **capture_kwargs,
    ) -> np.ndarray:
        """Capture a reproducible screenshot as an RGBA uint8 array.

        The frame is rendered offscreen, so two captures of the same viewer
        state produce byte-identical arrays and the result does not depend on
        a window being open, on the display's pixel ratio, or on which GUI
        toolkit the viewer targets.

        The capture shows the data **currently resident on the GPU** -- it does
        not reslice.  Capture from `on_ready` (or after ``launch`` /
        ``show`` / ``display`` have fired it) when a load may still be running.

        A viewer with **no canvas** still renders, fitting the camera to the
        scene, but it will have no data to show: slice requests are planned
        per canvas, so a viewer that never called `add_canvas` has never
        loaded anything.  Add a canvas and let the reslice finish first --
        ``cellier.convenience.capture`` does this for you.

        Parameters
        ----------
        canvas : UUID or None
            Which canvas's viewpoint to reproduce, from `canvases`.
            This selects a **viewpoint, not a surface**: the pixels always
            come from a fresh offscreen canvas.  With ``None`` (default) the
            viewer's single canvas is used, the scene is fitted if there is no
            canvas, and an ambiguous choice raises rather than guessing.
        size : tuple[int, int] or None
            ``(width, height)`` in pixels before *scale*.  Defaults to the
            selected canvas's physical size (so the on-screen framing is
            reproduced), or ``(600, 600)`` when there is no canvas.
        scale : float
            Multiplier applied to *size*.  ``scale=2`` doubles the resolution.
        frames : int or "converged"
            ``1`` (default) draws a single frame with temporal accumulation
            off.  ``"converged"`` draws the number of frames the accumulator
            needs to settle (44 at the default blend weight), which is what
            you want whenever ambient occlusion is enabled.  ``N`` draws
            exactly N accumulated frames.
        save : str, Path, or None
            When given, also write the frame to this path as a PNG.
        **capture_kwargs
            Forwarded to the capture helper (``max_frames``, ``residual``).

        Returns
        -------
        np.ndarray
            RGBA uint8 array of shape ``(height, width, 4)``.

        Raises
        ------
        ValueError
            If *canvas* is not one of this viewer's canvases, or if it is
            omitted while the viewer has more than one canvas.
        """
        frame = self._controller_screenshot(
            canvas=canvas, size=size, scale=scale, frames=frames, **capture_kwargs
        )
        if save is not None:
            write_png(save, frame)
        return frame

    def _controller_screenshot(
        self,
        *,
        canvas: UUID | None,
        size: tuple[int, int] | None,
        scale: float,
        frames: int | Literal["converged"],
        **capture_kwargs,
    ) -> np.ndarray:
        """Resolve which canvas to reproduce, then capture through it."""
        canvas_ids = self.canvases
        if canvas is not None:
            if canvas not in canvas_ids:
                raise ValueError(
                    f"canvas {canvas} is not one of this viewer's canvases "
                    f"{list(canvas_ids)}"
                )
            target = canvas
        elif len(canvas_ids) == 1:
            target = canvas_ids[0]
        elif not canvas_ids:
            # No canvas to copy a viewpoint from: fit the scene instead.
            return self._controller.screenshot_scene(
                self._scene.id,
                size=size,
                scale=scale,
                frames=frames,
                **capture_kwargs,
            )
        else:
            # Silently taking canvases[0] is how a screenshot of the wrong
            # view goes unnoticed.
            raise ValueError(
                f"this viewer has {len(canvas_ids)} canvases, so screenshot() "
                "cannot choose one for you. Pass canvas=<id> from "
                f"viewer.canvases: {list(canvas_ids)}"
            )
        return self._controller.screenshot(
            target, size=size, scale=scale, frames=frames, **capture_kwargs
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_file(self, path: str | Path) -> None:
        """Serialize the viewer model state to a JSON file.

        The file captures scenes, visuals, data stores, canvases with their
        camera models, and the render pipeline configuration.  Pass the
        path to `from_file` to restore an equivalent ``Viewer``.

        The cameras are saved with their pose, which `from_file`
        restores.  The ``gui`` toolkit is not saved; pass it to
        `from_file`.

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
        gui: Literal["qt", "anywidget", "offscreen"] = "qt",
    ) -> Viewer:
        """Restore a ``Viewer`` from a previously serialized file.

        The render pipeline configuration, scenes, visuals, data stores and
        canvases are restored from the file, and each camera starts at its
        saved pose.  ``launch`` / ``show`` / ``display`` keep that view
        (their default ``fit=None`` does not fit placed cameras); pass
        ``fit="ready"`` to fit to the data instead.  A camera that was never
        shown before saving (the 3D camera of a viewer saved in 2D) has no
        pose and is fitted the first time it is shown.

        Parameters
        ----------
        path : str or Path
            Path to a JSON file written by `to_file`.
        gui : {"qt", "anywidget", "offscreen"}
            Toolkit to build the canvases with; the file does not record
            one.  The canvases are built during this call, so ``"qt"`` (the
            default) needs a ``QApplication`` first.

        Returns
        -------
        Viewer

        Raises
        ------
        ValueError
            If the file contains zero or more than one scene.
        """
        controller = CellierController.from_file(path, gui=gui)
        scenes = list(controller._model.scenes.values())
        if len(scenes) != 1:
            raise ValueError(
                f"Expected exactly one scene in the file, found {len(scenes)}. "
                "Use CellierController.from_file directly for multi-scene models."
            )
        return cls._from_existing(controller, scenes[0])

    @classmethod
    def _from_existing(cls, controller: CellierController, scene: Scene) -> Viewer:
        """Construct a Viewer from a pre-built controller and scene.

        Bypasses ``__init__``; used by `from_file`.
        """
        obj = object.__new__(cls)
        obj._controller = controller
        obj._scene = scene
        obj._ready_callbacks: list[Callable[[], None]] = []
        obj._init_controls_registry()
        obj._init_overlays()
        return obj

    # ------------------------------------------------------------------
    # Canvas
    # ------------------------------------------------------------------

    def add_canvas(
        self,
        *,
        render_modes: set[str] | None = None,
        initial_dim: str | None = None,
        fov: float = 70.0,
        depth_range_3d: tuple[float, float] = (1.0, 8000.0),
        depth_range_2d: tuple[float, float] = (-500.0, 500.0),
        canvas_size: tuple[int, int] | None = None,
        fit_view_direction_3d: Mapping[AxisRef, float] | None = None,
        fit_up_3d: Mapping[AxisRef, float] | None = None,
    ) -> QWidget:
        """Create a canvas attached to this viewer's scene.

        Parameters
        ----------
        render_modes : set[str] or None
            Which camera modes to prepare. Defaults to the scene's own
            ``render_modes`` when ``None``.
        initial_dim : str or None
            Which mode is active first. Inferred from the scene's current
            ``displayed_axes`` when ``None``.
        fov : float
            Vertical field of view in degrees for the 3D camera. Default 70.
        depth_range_3d : tuple[float, float]
            ``(near, far)`` clip distances for the 3D camera.  Far is raised
            when the scene's data needs more (see `fit_camera`); near is
            kept.
        depth_range_2d : tuple[float, float]
            ``(near, far)`` clip distances for the 2D camera.
        canvas_size : tuple[int, int] or None
            Initial CSS pixel size for the anywidget canvas. Ignored for the
            Qt gui. Defaults to ``(600, 600)`` for the anywidget gui.
        fit_view_direction_3d, fit_up_3d : Mapping[AxisRef, float] or None
            The view direction and up vector the 3D camera is fitted with, each
            as the component along named world axes, e.g. ``{"z": -1.0}``.
            ``None`` (default) looks along minus all three displayed axes with
            the first displayed axis up.  See ``CellierController.add_canvas``.

        Returns
        -------
        QWidget or AnywidgetRenderCanvas or OffscreenRenderCanvas
            The canvas for this viewer's ``gui``.  On Qt, embed it with
            ``layout.addWidget(widget)``.
        """
        resolved_render_modes = (
            render_modes if render_modes is not None else set(self._scene.render_modes)
        )
        return self._controller.add_canvas(
            self._scene.id,
            render_modes=resolved_render_modes,
            initial_dim=initial_dim,
            fov=fov,
            depth_range_3d=depth_range_3d,
            depth_range_2d=depth_range_2d,
            canvas_size=canvas_size,
            fit_view_direction_3d=fit_view_direction_3d,
            fit_up_3d=fit_up_3d,
        )

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    def _resolve_data_store(self, data: _T | UUID) -> _T:
        if isinstance(data, UUID):
            return self._controller.get_data_store(data)  # type: ignore[return-value]
        return data

    # ------------------------------------------------------------------
    # Dims control
    # ------------------------------------------------------------------

    def set_displayed_dimensions(self, axis_names: Sequence[AxisRef]) -> None:
        """Set which axes are displayed, by name or by id.

        Switches the scene between 2D and 3D rendering by resolving
        *axis_names* to axis indices and calling the controller's dims API.
        Every axis keeps its slice position whether or not it is displayed,
        so an axis that goes from displayed back to sliced slices where it
        last was.

        Parameters
        ----------
        axis_names : sequence of str or UUID
            The axes to display, e.g. ``("y", "x")`` for 2D or
            ``("z", "y", "x")`` for 3D.  2 or 3 entries, each an axis name
            or an axis id of the scene's coordinate system.  An axis whose
            name another axis shares is given by id.

        Raises
        ------
        TypeError
            If an entry is neither a name nor an id.
        ValueError
            If *axis_names* does not have 2 or 3 entries, an entry names no
            axis or an ambiguous one, or an axis is given twice.
        """
        new_displayed = resolve_displayed_axes(
            self._scene.dims.world_coordinate_system, axis_names
        )
        self._controller.set_displayed_axes(self._scene.id, new_displayed)
        self._controller.fit_camera(self._scene.id)

    def set_slice_positions(
        self, positions: Mapping[int, float], *, interactive: bool = False
    ) -> None:
        """Move the slice position of one or more world axes.

        By default a **jump**: every visual loads in full at once.  With
        ``interactive=True``, or inside `dims_interaction`, it is a
        tick of a **scrub**: visuals with ``coarsest_while_moving`` on for the
        view load their coarse backstop only, and load in full when the scrub ends.
        See ``CellierController.update_slice_indices``.

        Parameters
        ----------
        positions : Mapping[int, float]
            World axis index -> world position.  Other axes keep theirs.
        interactive : bool
            Whether the move is a tick of a scrub.
        """
        self._controller.update_slice_indices(
            self._scene.id, positions, interactive=interactive
        )

    @contextmanager
    def dims_interaction(self) -> Generator[None, None, None]:
        """Scrub the dims for the length of a ``with`` block.

        Every slice-position move inside the block is a scrub tick, so a
        player or a scripted sweep loads coarse while it runs and in full
        when the block exits:

            with viewer.dims_interaction():
                for t in range(n_frames):
                    viewer.set_slice_positions({0: t})

        A sweep that wants every position at full resolution does not open
        one.
        """
        with self._controller.dims_interaction(self._scene.id):
            yield

    @contextmanager
    def transform_interaction(
        self, visual: UUID | object
    ) -> Generator[None, None, None]:
        """Drag a visual's transform for the length of a ``with`` block.

        Every assignment of the visual's ``transform`` inside the block is a
        tick of one drag (``CellierController.transform_interaction``):

            with viewer.transform_interaction(visual):
                for angle in angles:
                    visual.transform = rotated(angle)

        Parameters
        ----------
        visual : UUID or visual
            The visual, or its id.
        """
        visual_id = visual if isinstance(visual, UUID) else visual.id
        with self._controller.transform_interaction(visual_id):
            yield

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------

    def _camera_canvas(self, canvas: UUID | None) -> UUID:
        """Resolve the canvas a camera call targets (the only one by default)."""
        canvas_ids = self.canvases
        if canvas is not None:
            if canvas not in canvas_ids:
                raise ValueError(
                    f"canvas {canvas} is not one of this viewer's canvases "
                    f"{list(canvas_ids)}"
                )
            return canvas
        if len(canvas_ids) != 1:
            raise ValueError(
                f"This viewer has {len(canvas_ids)} canvases; pass canvas= to "
                f"say whose camera is meant."
            )
        return canvas_ids[0]

    def get_camera_state(self, *, canvas: UUID | None = None) -> CameraState:
        """Return a snapshot of a canvas's camera.

        Parameters
        ----------
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) is the viewer's
            single canvas.

        Returns
        -------
        CameraState

        Raises
        ------
        ValueError
            If *canvas* is not this viewer's, or is omitted while the viewer
            does not have exactly one canvas.
        """
        return self._controller.get_camera_state(self._camera_canvas(canvas))

    def set_camera_state(
        self,
        state: CameraState,
        *,
        canvas: UUID | None = None,
        interactive: bool = False,
    ) -> None:
        """Move a canvas's camera to *state*.

        By default a **jump**: multiscale image and labels reslice at once
        for the new view.  With ``interactive=True``, or inside
        `camera_interaction`, it is a tick of a **motion**: nothing is
        resliced until the motion ends.  See
        ``CellierController.set_camera_state``.

        Parameters
        ----------
        state : CameraState
            The state to apply; `get_camera_state` returns one.
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) is the viewer's
            single canvas.
        interactive : bool
            Whether the move is a tick of a motion.

        Raises
        ------
        ValueError
            If the canvas cannot be resolved (see `get_camera_state`),
            *state* is for the other kind of camera, or its
            ``controller_state`` is for the other kind of controller.
        """
        self._controller.set_camera_state(
            self._camera_canvas(canvas), state, interactive=interactive
        )

    def fit_camera(
        self,
        *,
        canvas: UUID | None = None,
        interactive: bool = False,
        only_visible_visuals: bool = False,
    ) -> None:
        """Fit the camera to the box the scene's data occupies.

        A jump, like `set_camera_state`.  See
        `CellierController.fit_camera` for how the box and the far plane are
        worked out.

        Parameters
        ----------
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) fits every canvas of
            the viewer.
        interactive : bool
            Whether the move is a tick of a camera motion instead of a jump.
        only_visible_visuals : bool
            Fit to the visuals that are shown only.  The far plane still keeps
            every visual in view.  Default ``False``: hidden visuals count.

        Raises
        ------
        ValueError
            If *canvas* is not one of this viewer's canvases.
        """
        if canvas is not None:
            canvas = self._camera_canvas(canvas)
        self._controller.fit_camera(
            self._scene.id,
            canvas,
            interactive=interactive,
            only_visible_visuals=only_visible_visuals,
        )

    @contextmanager
    def camera_interaction(
        self, *, canvas: UUID | None = None
    ) -> Generator[None, None, None]:
        """Move a camera as one motion for the length of a ``with`` block.

        Every camera move inside the block is a tick of a motion, so a
        fly-through reslices once, when the block exits, instead of at every
        pose:

            with viewer.camera_interaction():
                for pose in path:
                    viewer.set_camera_state(pose)

        Parameters
        ----------
        canvas : UUID or None
            One of `canvases`.  ``None`` (default) is the viewer's
            single canvas.

        Raises
        ------
        ValueError
            If the canvas cannot be resolved; see `get_camera_state`.
        """
        with self._controller.camera_interaction(self._camera_canvas(canvas)):
            yield

    # ------------------------------------------------------------------
    # Visual add methods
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
        transform: BaseTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
        render_config: InMemoryImageRenderConfig | None = None,
    ) -> ImageVisual:
        """Add an in-memory image visual.

        One visual draws the image single-channel or composited; see
        `cellier.controller.CellierController.add_image`.

        Parameters
        ----------
        data : ImageMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : InMemoryImageAppearance or None
            Shared by both modes.  ``None`` uses the defaults.
        name : str
            Human-readable label. Default ``"image"``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            image's fields are chosen with ``ImageControl(fields=[...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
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
        transform : BaseTransform or None
            Data-to-world transform.  Identity when ``None``.
        outline : VisualOutline or None
            Screen-space outline assignment.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.
        pick_write : bool
            Whether the visual writes to the pick buffer.  Default ``True``.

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
        render_config : InMemoryImageRenderConfig or None
            The GPU configuration of the brick route, which draws a tilted
            2D view of the image.  ``None`` uses the defaults.

        Returns
        -------
        ImageVisual
        """
        controls = validate_controls(controls, "image", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_image(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            single=single,
            channel_axis=channel_axis,
            composite=composite,
            channels=channels,
            max_channels=max_channels,
            transform=transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
            render_planes=render_planes,
            render_config=render_config,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_labels(
        self,
        data: LabelMemoryStore | UUID,
        appearance: BaseLabelsAppearance | None = None,
        name: str = "labels",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        outline_selected_labels: dict[int, int] | None = None,
        outline_mode: OutlineMode = "per_label",
        outline_depth_range: tuple[float, float] | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
        render_config: InMemoryLabelRenderConfig | None = None,
    ) -> LabelMemoryVisual:
        """Add an in-memory label visual.

        Parameters
        ----------
        data : LabelMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : BaseLabelsAppearance or None
            Appearance parameters. Defaults to ``InMemoryLabelsAppearance()``
            when ``None``.
        name : str
            Human-readable label. Default ``"labels"``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.
        outline_selected_labels : dict[int, int] or None
            Maps a label value to the palette slot the selection layer draws
            it in.  ``None`` (default) selects no label, so an outlined
            labels visual shows boundaries only.
        outline_mode : str
            How the labels are outlined: ``"per_label"``, ``"whole_object"``,
            ``"all_boundaries"`` or ``"depth_threshold"``.  ``"per_label"``
            (default) outlines the label values in
            ``outline_selected_labels``, each in its own slot's colour.
            ``"whole_object"`` outlines the volume as one silhouette and
            ``"all_boundaries"`` every label's boundary, both in the colour
            of the ``outline`` slot.  ``"depth_threshold"`` is
            ``"all_boundaries"`` and also a line where one part of a label
            passes in front of another part of the same label.
        outline_depth_range : tuple[float, float] or None
            ``(start, solid)`` of the depth lines of ``"depth_threshold"``
            mode, as fractions of the distance from the camera: a jump in
            depth of ``start`` is where a line begins and from ``solid`` up
            it is drawn in full.  ``None`` (default) keeps the model's
            default, ``(0.01, 0.06)``.  No effect in the other modes.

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

        render_config : InMemoryLabelRenderConfig or None
            The GPU configuration of the brick route, which draws a tilted
            2D view of the labels.  ``None`` uses the defaults.

        Returns
        -------
        LabelMemoryVisual
        """
        controls = validate_controls(controls, "labels", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_labels(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            outline_selected_labels=outline_selected_labels,
            outline_mode=outline_mode,
            outline_depth_range=outline_depth_range,
            clipping_planes=clipping_planes,
            render_planes=render_planes,
            render_config=render_config,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_mesh(
        self,
        data: MeshMemoryStore | UUID,
        appearance: MeshAppearance,
        name: str = "mesh",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        section: MeshSectionConfig | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> MeshVisual:
        """Add a mesh visual.

        Parameters
        ----------
        data : MeshMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : MeshFlatAppearance or MeshPhongAppearance
            Appearance parameters.
        name : str
            Human-readable label. Default ``"mesh"``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.
        section : MeshSectionConfig or None
            How the mesh is drawn in a 2D view: the outline and fill of its
            cross-section, and whether the cut is the slice plane
            (``mode="cut"``) or the scene's slab (``mode="slab"``).
            ``None`` (default) is an outline and a fill of the cut.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        MeshVisual
        """
        controls = validate_controls(controls, "mesh", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_mesh(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            section=section,
            clipping_planes=clipping_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_multiscale_mesh(
        self,
        data: MultiscaleMeshStore | UUID,
        appearance: MeshAppearance,
        name: str = "mesh",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        section: MeshSectionConfig | None = None,
        lod: GeometryLodConfig | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> MultiscaleMeshVisual:
        """Add a mesh with levels of detail.

        Two levels are kept loaded, the finest and one coarse level.  A new
        position shows the coarse level first and the finest when it has
        loaded; a dims scrub loads the coarse level only until it ends.

        Parameters
        ----------
        data : MultiscaleMeshStore or UUID
            The mesh's levels, finest first, or the UUID of an
            already-registered store.
        appearance : MeshFlatAppearance or MeshPhongAppearance
            Appearance parameters, shared by both levels.
        name : str
            Human-readable label. Default ``"mesh"``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment; see `add_mesh`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion; see
            `add_mesh`.
        pick_write : bool
            Whether the visual writes to the pick buffer; see
            `add_mesh`.
        section : MeshSectionConfig or None
            How the mesh is drawn in a 2D view; see `add_mesh`.
        lod : GeometryLodConfig or None
            Which coarse level is kept (the coarsest by default), and what a
            dims scrub loads and draws.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        MultiscaleMeshVisual
        """
        controls = validate_controls(controls, "multiscale_mesh", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_multiscale_mesh(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            section=section,
            lod=lod,
            clipping_planes=clipping_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_points(
        self,
        data: PointsMemoryStore | UUID,
        appearance: PointsMarkerAppearance | None = None,
        name: str = "points",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> PointsVisual:
        """Add a points visual.

        Parameters
        ----------
        data : PointsMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : PointsMarkerAppearance or None
            Appearance parameters. Defaults to ``PointsMarkerAppearance()``
            when ``None``.
        name : str
            Human-readable label. Default ``"points"``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        PointsVisual
        """
        controls = validate_controls(controls, "points", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_points(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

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
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_config: MultiscaleGaussianSplatRenderConfig | None = None,
    ) -> MultiscaleGaussianSplatVisual:
        """Add single-molecule localizations, drawn as Gaussians of light.

        Parameters
        ----------
        data : MultiscaleGaussianSplatMemoryStore, GaussianSplatParquetStore or UUID
            Backing data store or the UUID of an already-registered store.
        channels : dict[int, GaussianSplatChannelAppearance]
            How each channel is drawn, by its number in the store.  A channel
            left out is not drawn or loaded.  Each needs ``contrast_limits``,
            in localizations per square data unit, and a ``color``.
            `estimate_contrast_limits` gives limits to start from.
        appearance : MultiscaleGaussianSplatAppearance or None
            Shared by the channels.  Defaults to ``MultiscaleGaussianSplatAppearance()``
            when ``None``.
        name : str
            Human-readable label. Default ``"multiscale_gaussian_splat"``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``GaussianSplatControl([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        highlight : GaussianSplatHighlight or None
            Localizations set apart by where they are.  Default none.
        pick_write : bool
            Whether the localizations can be picked.  Default ``True``.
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
        MultiscaleGaussianSplatVisual
        """
        controls = validate_controls(controls, "multiscale_gaussian_splat", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_gaussian_splat_multiscale(
            self._resolve_data_store(data),
            self._scene.id,
            channels,
            appearance,
            name,
            highlight=highlight,
            transform=transform,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
            render_config=render_config,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_gaussian_splat(
        self,
        data: GaussianSplatMemoryStore | UUID,
        channels: dict[int, GaussianSplatChannelAppearance],
        appearance: InMemoryGaussianSplatAppearance | None = None,
        name: str = "gaussian_splat_memory",
        transform: BaseTransform | None = None,
    ) -> GaussianSplatVisual:
        """Add Gaussian splats that are rewritten as often as every frame.

        Write frames with ``data.write(...)`` or ``data.write_instances(...)``
        from the GUI thread; each goes straight to the GPU and is drawn on
        the next frame.  Canvases draw at most ``max_fps`` frames a second
        (default 30).

        Parameters
        ----------
        data : GaussianSplatMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        channels : dict[int, GaussianSplatChannelAppearance]
            How each channel is drawn, by the number splats carry (0 to 63).
            Contrast limits are in summed weight per square data unit.
        appearance : InMemoryGaussianSplatAppearance or None
            Shared by the channels.  Defaults to ``InMemoryGaussianSplatAppearance()``.
        name : str
            Human-readable label.  Default ``"gaussian_splat_memory"``.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.

        Returns
        -------
        GaussianSplatVisual
        """
        return self._controller.add_gaussian_splat(
            self._resolve_data_store(data),
            self._scene.id,
            channels,
            appearance,
            name,
            transform=transform,
        )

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
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> GraphVisual:
        """Add a spatial-graph visual.

        Parameters
        ----------
        data : GraphMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : GraphAppearance or None
            Appearance parameters. Defaults to ``GraphAppearance()`` when
            ``None``.
        name : str
            Human-readable label. Default ``"graph"``.
        trail : dict[int, TrailConfig] or None
            Axis index -> window configuration. Extends the slab on that
            axis and optionally fades elements by distance from the current
            slice index. An out-of-range axis raises ``ValueError``.
        transform : BaseTransform or None
            Data-to-world transform. When ``None`` the store's own transform
            is used if it has one (a geff file's per-axis scale and offset),
            and identity otherwise.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        GraphVisual
        """
        controls = validate_controls(controls, "graph", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_graph(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            transform,
            trail,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_lines(
        self,
        data: LinesMemoryStore | UUID,
        appearance: LinesMemoryAppearance | None = None,
        name: str = "lines",
        transform: BaseTransform | None = None,
        controls: list[Control] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> LinesVisual:
        """Add a lines visual.

        Parameters
        ----------
        data : LinesMemoryStore or UUID
            Backing data store or the UUID of an already-registered store.
        appearance : LinesMemoryAppearance or None
            Appearance parameters. Defaults to ``LinesMemoryAppearance()``
            when ``None``.
        name : str
            Human-readable label. Default ``"lines"``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        LinesVisual
        """
        controls = validate_controls(controls, "lines", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_lines(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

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
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
    ) -> MultiscaleImageVisual:
        """Add a multiscale image visual.

        Parameters
        ----------
        data : BaseDataStore or UUID
            Backing multiscale data store or UUID of an already-registered store.
        appearance : MultiscaleImageAppearance or None
            Shared by both modes, including the LOD settings.
        name : str
            Human-readable label. Default ``"image"``.
        render_config : MultiscaleImageRenderConfig or None
            GPU cache configuration.  Uses defaults when ``None``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            image's fields are chosen with ``ImageControl(fields=[...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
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
        pick_write : bool
            Whether the visual writes to the pick buffer.  Default ``True``.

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

        Returns
        -------
        MultiscaleImageVisual
        """
        controls = validate_controls(controls, "multiscale_image", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_image_multiscale(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            render_config,
            transform,
            single=single,
            channel_axis=channel_axis,
            composite=composite,
            channels=channels,
            max_channels=max_channels,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
            render_planes=render_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

    def add_masked_image(
        self,
        mask: BaseDataStore | UUID,
        value: BaseDataStore | UUID,
        value_to_mask: AffineTransform | np.ndarray | None = None,
        transform: AffineTransform | None = None,
        appearance: MaskedImageAppearance | None = None,
        single: MaskedImageSingleAppearance | None = None,
        render_config: MaskedImageRenderConfig | None = None,
        name: str = "masked image",
        controls: list[Control] | None = None,
        *,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> MaskedImageVisual:
        """Add a MaskedImage: a mask's isosurface coloured by a value image.

        The surface is found and lit in *mask* at ``single.iso_threshold``
        and coloured from *value*.  In 3D the colour is the max, mean or min
        of the value along the surface normal over ``single.surface_thickness``;
        in 2D the thickness is the width of a contour band, each pixel
        showing its own value.  See
        `cellier.controller.CellierController.add_masked_image`.

        Parameters
        ----------
        mask : BaseDataStore or UUID
            The image whose isosurface is drawn, in memory or multiscale, or
            the UUID of a registered store.
        value : BaseDataStore or UUID
            The image the surface is coloured from, in memory or multiscale,
            on its own grid, or the UUID of a registered store.
        value_to_mask : AffineTransform, array-like or None
            Value level-0 data coordinates to mask level-0 data coordinates.
            ``None`` (default): the two share a grid.
        transform : AffineTransform or None
            The mask's data-to-world transform; the value follows it.
            Defaults to the identity.
        appearance : MaskedImageAppearance or None
            Shared appearance, including each image's level of detail.
        single : MaskedImageSingleAppearance or None
            The surface's appearance: the value's colour map, ``clim`` and
            opacity, the mask's ``iso_threshold``, and the thickness and band
            fields.
        render_config : MaskedImageRenderConfig or None
            Block size and each image's GPU budget (1,100 MiB each by
            default, allocated whatever the image's size).
        name : str
            Human-readable label.  Default ``"masked image"``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks, in
            the order of the list.  ``ImageControl(fields=[...])`` takes the
            surface and band rows (``surface_thickness``,
            ``surface_placement``, ``surface_projection``,
            ``surface_min_width_px``, ``band_rays``, ``band_cap``) and the
            3D ``target_bricks`` row beside ``visible``, ``color_map``,
            ``clim``, ``opacity`` and ``iso_threshold``.  ``None``
            (default) or an empty list shows none.
        outline, ambient_occlusion, pick_write, clipping_planes
            As `add_image_multiscale`; clipping planes are in the
            mask store's level-0 data coordinates.

        Returns
        -------
        MaskedImageVisual
        """
        controls = validate_controls(controls, "masked_image", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_masked_image(
            self._resolve_data_store(mask),
            self._resolve_data_store(value),
            self._scene.id,
            value_to_mask=value_to_mask,
            transform=transform,
            appearance=appearance,
            single=single,
            render_config=render_config,
            name=name,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            clipping_planes=clipping_planes,
        )
        self._store_controls([visual.id], controls)
        return visual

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
        pick_write: bool = True,
        outline_selected_labels: dict[int, int] | None = None,
        outline_mode: OutlineMode = "per_label",
        outline_depth_range: tuple[float, float] | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
    ) -> MultiscaleLabelVisual:
        """Add a multiscale label visual.

        Parameters
        ----------
        data : BaseDataStore or UUID
            Backing multiscale label store or UUID of an already-registered store.
        appearance : MultiscaleLabelsAppearance or None
            Visual appearance parameters.  Defaults to
            ``MultiscaleLabelsAppearance()`` when ``None``.
        name : str
            Human-readable label. Default ``"labels"``.
        render_config : MultiscaleLabelRenderConfig or None
            LOD and rendering configuration. Uses
            defaults when ``None``.
        transform : BaseTransform or None
            Data-to-world transform. Defaults to identity when ``None``.
        controls : list[Control] or None
            The controls to show for this visual in the layout's docks: a
            list of control models, drawn in the order of the list.  The
            visual's fields are chosen with ``FieldControls([...])``.
            ``None`` (default) or an empty list shows none.  The
            models are `Control` and the ``*Control`` classes beside it.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled; see
            ``outline_enabled``.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.
        outline_selected_labels : dict[int, int] or None
            Maps a label value to the palette slot the selection layer draws
            it in.  ``None`` (default) selects no label, so an outlined
            labels visual shows boundaries only.
        outline_mode : str
            How the labels are outlined: ``"per_label"``, ``"whole_object"``,
            ``"all_boundaries"`` or ``"depth_threshold"``.  ``"per_label"``
            (default) outlines the label values in
            ``outline_selected_labels``, each in its own slot's colour.
            ``"whole_object"`` outlines the volume as one silhouette and
            ``"all_boundaries"`` every label's boundary, both in the colour
            of the ``outline`` slot.  ``"depth_threshold"`` is
            ``"all_boundaries"`` and also a line where one part of a label
            passes in front of another part of the same label.
        outline_depth_range : tuple[float, float] or None
            ``(start, solid)`` of the depth lines of ``"depth_threshold"``
            mode, as fractions of the distance from the camera: a jump in
            depth of ``start`` is where a line begins and from ``solid`` up
            it is drawn in full.  ``None`` (default) keeps the model's
            default, ``(0.01, 0.06)``.  No effect in the other modes.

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

        Returns
        -------
        MultiscaleLabelVisual
        """
        controls = validate_controls(controls, "multiscale_labels", name)
        self._check_controls_docks(controls, name)
        visual = self._controller.add_labels_multiscale(
            self._resolve_data_store(data),
            self._scene.id,
            appearance,
            name,
            render_config,
            transform,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            outline_selected_labels=outline_selected_labels,
            outline_mode=outline_mode,
            outline_depth_range=outline_depth_range,
            clipping_planes=clipping_planes,
            render_planes=render_planes,
        )
        self._store_controls([visual.id], controls)
        return visual
