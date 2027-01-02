"""Canvas widget builder for the cellier Viewer convenience layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from cellier.controller import CellierController
    from cellier.convenience._hosts import LayoutHost
    from cellier.convenience._viewer import Viewer
    from cellier.gui._axis_values import AxisValues
    from cellier.gui._constants import GuiName
    from cellier.gui.anywidget._dims_panel import AnywidgetDimsPanel
    from cellier.gui.qt import QtCanvasWidget
    from cellier.gui.terminal._canvas_widget import CanvasWidget
    from cellier.gui.terminal._dims_panel import TerminalDimsControl
    from cellier.render.canvas_view import CanvasView
    from cellier.scene.scene import Scene
    from cellier.transform import AxisRef


def _resolve_gui(viewer: Viewer, gui: str | None) -> str:
    """Resolve the requested *gui*, defaulting to and validating against viewer.gui."""
    if gui is None:
        return viewer.gui
    if gui != viewer.gui:
        raise ValueError(
            f"gui={gui!r} conflicts with viewer.gui={viewer.gui!r}. "
            "Build the canvas with the same gui the viewer was created with."
        )
    return gui


@dataclass
class AnywidgetCanvasView:
    """An anywidget canvas leaf plus its dims panel leaf.

    Returned by `build_canvas_widget` for ``gui="anywidget"``.  Composes
    to a single column: canvas above the dims sliders.

    Appearance controls are not part of this view; put them beside the
    canvas with ``Layout(left_dock=AppearanceControls())``.

    Attributes
    ----------
    canvas : object
        The ``rendercanvas`` anywidget canvas.
    dims : AnywidgetDimsPanel
        Axis slice sliders plus the 2D/3D toggle button, below the canvas.
    canvas_size : tuple[int, int]
        The CSS pixel size the canvas was constructed with.  Reused by
        `compose` as the column's responsive min-width floor.
    canvas_view : CanvasView or None
        The render layer's view of the canvas.
    make_dims : callable or None
        Builds the dims panel again, given the old one's ``toggle_axes``.
        With it, a closed view can be composed again.
    connect_dims : callable or None
        Called with each dims panel this view builds after the first, to
        connect it to the bus.
    """

    canvas: object
    dims: AnywidgetDimsPanel
    canvas_size: tuple[int, int] = (600, 600)
    canvas_view: CanvasView | None = None
    make_dims: Callable[[tuple | None], AnywidgetDimsPanel] | None = None
    connect_dims: Callable[[AnywidgetDimsPanel], None] | None = None
    _column: object = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def dims_control(self) -> AnywidgetDimsPanel:
        """The bus-facing dims widget, under the name every leaf uses.

        ``QtCanvasWidget`` spells it ``dims_control``; this spells it ``dims``.
        One name lets the shared canvas builder wire either without asking
        which toolkit it is holding.
        """
        return self.dims

    def compose(self, host: LayoutHost) -> object:
        """Arrange canvas above dims, floored at ``canvas_size[0]``.

        Called by the viewer's layout, which supplies *host* (an internal
        layout backend); not meant to be called from user code.  After
        `close` it builds a new dims panel for the same canvas.
        """
        if self._closed:
            if self.make_dims is None:
                raise RuntimeError(
                    "This canvas view was closed and cannot build its dims panel "
                    "again; make a new one with build_canvas_widget()."
                )
            self.dims = self.make_dims(self.dims.toggle_axes)
            self._closed = False
            if self.connect_dims is not None:
                self.connect_dims(self.dims)
        self._column = host.stack(
            [host.leaf(self.canvas), host.leaf(self.dims)],
            min_width=self.canvas_size[0],
        )
        return self._column

    def close(self) -> None:
        """Take the canvas out and unsubscribe the dims panel from the bus.

        The canvas belongs to the viewer: it stays as it is, and `compose`
        shows it again.
        """
        if self._closed:
            return
        self._closed = True
        # A Jupyter box closes its children with itself.  marimo's stacks are
        # plain output and have none.
        column, self._column = self._column, None
        children = getattr(column, "children", None)
        if children is not None:
            column.children = [child for child in children if child is not self.canvas]
        if self.canvas_view is not None:
            self.canvas_view.front_end_closed()
        self.dims.close()


@dataclass
class TerminalCanvasView:
    """A terminal canvas and its dims control.

    Returned by `build_canvas_widget` for ``gui="terminal"``.  It is no widget
    itself: a Textual widget belongs to one app, so each time the viewer is
    shown `compose` makes new ones round the same canvas.

    Attributes
    ----------
    canvas_view : CanvasView
        The render layer's view of the canvas.
    dims : TerminalDimsControl
        The slice sliders and the 2D/3D toggle, below the canvas.
    make_dims : callable
        Builds the dims control again, given the old one's ``toggle_axes``.
    connect_dims : callable or None
        Called with each dims control this view builds after the first, to
        connect it to the bus.
    """

    canvas_view: CanvasView
    dims: TerminalDimsControl
    make_dims: Callable[[tuple | None], TerminalDimsControl]
    connect_dims: Callable[[TerminalDimsControl], None] | None = None
    _cells: CanvasWidget | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def dims_control(self) -> TerminalDimsControl:
        """The dims control, under the name every leaf uses."""
        return self.dims

    def compose(self, host: LayoutHost) -> object:
        """Put the canvas above the dims control.  Called by the layout."""
        from cellier.gui.terminal._canvas_widget import CanvasWidget

        if self._closed:
            self.dims = self.make_dims(self.dims.toggle_axes)
            self._closed = False
            if self.connect_dims is not None:
                self.connect_dims(self.dims)
        self._cells = CanvasWidget(self.canvas_view.widget)
        return host.stack([self._cells, host.leaf(self.dims)])

    def close(self) -> None:
        """Take the canvas out, and unsubscribe the dims control from the bus.

        The canvas belongs to the viewer: it stays as it is, and `compose`
        shows it again.
        """
        if self._closed:
            return
        self._closed = True
        if self._cells is not None:
            self._cells.leave()
            self._cells = None
        self.canvas_view.front_end_closed()
        self.dims.close()


def build_canvas_view(
    controller: CellierController,
    scene: Scene,
    axis_values: Mapping[int, AxisValues],
    *,
    backend,
    render_modes: set[str] | None = None,
    initial_dim: str | None = None,
    fov: float = 70.0,
    depth_range_3d: tuple[float, float] = (1.0, 8000.0),
    depth_range_2d: tuple[float, float] = (-500.0, 500.0),
    canvas_size: tuple[int, int] | None = None,
    fit_view_direction_3d: Mapping[AxisRef, float] | None = None,
    fit_up_3d: Mapping[AxisRef, float] | None = None,
):
    """Build a wired canvas leaf for *scene*, reusing any existing canvas.

    One builder for every toolkit.  If *scene* already has a canvas -- one
    restored by ``from_file``, say -- that canvas and its camera state are
    reused; otherwise a new one is created.  *backend* decides which widget
    wraps it, and the dims control is wired to the bus here so the wiring is
    stated once rather than once per toolkit.

    Parameters
    ----------
    controller : CellierController
        The controller owning *scene*.
    scene : Scene
        The scene whose canvas this leaf controls.
    axis_values : Mapping[int, AxisValues]
        Axis index to the values that axis's slider can take.
    backend : GuiBackend
        Supplies the toolkit's canvas widget.
    render_modes : set[str] or None
        Camera modes to prepare on a new canvas.  Defaults to the scene's own.
        Ignored when reusing an existing canvas, as are the arguments below.
    initial_dim : str or None
        Active mode for a new canvas.  Inferred from the scene when ``None``.
    fov : float
        Vertical field of view in degrees for a new 3D camera.
    depth_range_3d, depth_range_2d : tuple[float, float]
        ``(near, far)`` clip distances for a new 3D / 2D camera.  The 3D far
        is raised when the scene's data needs more.
    canvas_size : tuple[int, int] or None
        Initial CSS pixel size.  Meaningful to the anywidget backend only.
    fit_view_direction_3d, fit_up_3d : Mapping[AxisRef, float] or None
        The view direction and up vector the 3D camera is fitted with, each
        as the component along named world axes, e.g. ``{"z": -1.0}``.
        ``None`` (default) looks along minus all three displayed axes with
        the first displayed axis up.  See ``CellierController.add_canvas``.

    Notes
    -----
    A **new** canvas on a scene that renders both ways also moves the scene's
    displayed axes to the middle of their slider range.  Every axis keeps a
    slice position while displayed, and a scene starts every one at 0 -- the
    edge of the data, where a first switch from 3D to 2D would land on a blank
    plane.  A scene that renders one way (an ``OrthoViewer`` panel) has no
    toggle, so nothing is moved; nor is anything moved on a reused canvas, so
    a restored session stays put.
    """
    from cellier.gui._axis_values import coerce_axis_values

    # Validated here, before a canvas is created, so a bad mapping fails
    # without leaving a half-built canvas on the scene.
    axis_values = coerce_axis_values(axis_values)
    canvas_ids = controller.get_canvas_ids(scene.id)
    if not canvas_ids:
        controller.add_canvas(
            scene.id,
            render_modes=set(scene.render_modes)
            if render_modes is None
            else render_modes,
            initial_dim=initial_dim,
            fov=fov,
            depth_range_3d=depth_range_3d,
            depth_range_2d=depth_range_2d,
            canvas_size=canvas_size,
            fit_view_direction_3d=fit_view_direction_3d,
            fit_up_3d=fit_up_3d,
        )
        canvas_ids = controller.get_canvas_ids(scene.id)
        _center_displayed_axes(controller, scene, axis_values)

    view = backend.canvas_view(
        scene,
        controller.get_canvas_view(canvas_ids[-1]),
        axis_values,
        canvas_size=canvas_size,
    )

    def connect_dims(dims) -> None:
        controller.connect_widget(dims, subscription_specs=dims.subscription_specs())

    connect_dims(view.dims_control)
    # Closed and shown again, the view has a new dims control.
    view.connect_dims = connect_dims
    return view


def _center_displayed_axes(
    controller: CellierController,
    scene: Scene,
    axis_values: Mapping[int, AxisValues],
) -> None:
    """Move each displayed continuous axis's stored position to its midpoint.

    Only for a scene with a 2D/3D toggle, which is what would slice at the
    stored position.  A discrete axis has no meaningful middle and is left
    where it is, as is an axis with no slider values.
    """
    from cellier.gui._axis_values import ContinuousAxisValues

    if not {"2d", "3d"} <= {str(mode) for mode in scene.render_modes}:
        return
    selection = scene.dims.selection
    updates = {
        int(axis): (spec.min + spec.max) / 2.0
        for axis, spec in axis_values.items()
        if int(axis) in selection.displayed_axes
        and isinstance(spec, ContinuousAxisValues)
    }
    if updates:
        controller.update_slice_indices(scene.id, updates)


def build_canvas_widget(
    viewer: Viewer,
    axis_values: Mapping[int, AxisValues],
    *,
    gui: GuiName | None = None,
    render_modes: set[str] | None = None,
    initial_dim: str | None = None,
    fov: float = 70.0,
    depth_range_3d: tuple[float, float] = (1.0, 8000.0),
    depth_range_2d: tuple[float, float] = (-500.0, 500.0),
    canvas_size: tuple[int, int] | None = None,
    fit_view_direction_3d: Mapping[AxisRef, float] | None = None,
    fit_up_3d: Mapping[AxisRef, float] | None = None,
) -> QtCanvasWidget | AnywidgetCanvasView | TerminalCanvasView:
    """Build a canvas widget with wired dims sliders for the viewer.

    Reuses the viewer's scene's canvas if it has one -- one restored by
    ``from_file``, or added with ``add_canvas`` -- with its camera state, and
    otherwise creates one.  Either way the dims sliders are connected to the
    controller event bus.  For ``gui="qt"`` this returns a
    ``QtCanvasWidget`` (canvas above a dims slider panel); for
    ``gui="anywidget"`` it returns an `AnywidgetCanvasView` holding the
    canvas and control-panel leaves plus a ``compose(host)`` method; for
    ``gui="terminal"`` a ``TerminalCanvasView``, made the same way.

    Parameters
    ----------
    viewer : Viewer
        The viewer to attach the canvas to.
    axis_values : Mapping[int, AxisValues]
        Axis index to the values that axis's slider can take: a
        ``ContinuousAxisValues`` for a free slider or a
        ``DiscreteAxisValues`` for one that steps through listed values.
        Typically obtained from
        `cellier.convenience.axis_values_from_viewer`, with any
        discrete axes replaced by the caller.
    gui : "qt", "anywidget", "terminal", or None
        GUI toolkit.  Defaults to ``viewer.gui`` when ``None``; raises if it
        conflicts with ``viewer.gui``.
    render_modes : set[str] or None
        Which camera modes to prepare on a new canvas.  Defaults to the
        scene's own ``render_modes``.  This and the arguments below up to
        *fit_up_3d* are ignored when an existing canvas is reused, except
        *canvas_size*, which still sizes the anywidget view.
    initial_dim : str or None
        Which mode is active first on a new canvas.  Inferred from the
        scene's current ``displayed_axes`` when ``None``.
    fov : float
        Vertical field-of-view in degrees for the 3D perspective camera.
        Default ``70.0``.
    depth_range_3d : tuple[float, float]
        ``(near, far)`` clip distances for the 3D camera.
        Default ``(1.0, 8000.0)``.  Far is raised when the scene's data
        needs more; near is kept.
    depth_range_2d : tuple[float, float]
        ``(near, far)`` clip distances for the 2D camera.
        Default ``(-500.0, 500.0)``.
    canvas_size : tuple[int, int] or None
        Initial CSS pixel size for the anywidget canvas.  Ignored for the Qt
        gui.  Defaults to ``(600, 600)`` for the anywidget gui.
    fit_view_direction_3d, fit_up_3d : Mapping[AxisRef, float] or None
        The view direction and up vector the 3D camera is fitted with, each
        as the component along named world axes, e.g. ``{"z": -1.0}``.
        ``None`` (default) looks along minus all three displayed axes with
        the first displayed axis up.  See ``CellierController.add_canvas``.

    Returns
    -------
    QtCanvasWidget or AnywidgetCanvasView
        For ``gui="qt"``, a widget composing the render surface and dims
        slider panel (embed ``canvas_widget.widget``).  For
        ``gui="anywidget"``, an `AnywidgetCanvasView`.

    Raises
    ------
    ValueError
        If *gui* conflicts with ``viewer.gui`` or is not recognised.
    """
    from cellier.convenience._backend import backend_for

    gui = _resolve_gui(viewer, gui)
    # Resolving the backend is also what refuses a gui with no widgets.
    backend = backend_for(
        gui, lacks="no embeddable widget, so no canvas widget can be built for it"
    )
    _ensure_qapplication(gui)
    return build_canvas_view(
        viewer.controller,
        viewer.scene,
        axis_values,
        backend=backend,
        render_modes=render_modes,
        initial_dim=initial_dim,
        fov=fov,
        depth_range_3d=depth_range_3d,
        depth_range_2d=depth_range_2d,
        canvas_size=canvas_size,
        fit_view_direction_3d=fit_view_direction_3d,
        fit_up_3d=fit_up_3d,
    )


def _ensure_qapplication(gui: str) -> None:
    """Create a ``QApplication`` if the Qt backend needs one and has none.

    Building a Qt widget without one crashes, and the convenience API is meant
    to be callable from a bare script, so this is the one place that quietly
    makes one.
    """
    if gui != "qt":
        return
    import sys

    from PySide6.QtWidgets import QApplication

    from cellier.convenience._launch import MADE_BY_CELLIER

    if QApplication.instance() is None:
        QApplication([sys.argv[0]]).setProperty(MADE_BY_CELLIER, True)
