"""Which widget classes a toolkit provides (the ``GuiBackend`` seam).

A *backend* answers "which widget class serves this control"; a *host*
(`cellier.convenience._hosts`) answers "how are widgets composed and
presented".  The split is what lets one anywidget backend serve two hosts,
Jupyter and marimo, and it is what lets the layout walk in
`cellier.convenience.layout._walk` be written once.

Deliberately **not** a registry.  There are three backends, named here and
looked up through `backend_for`.

Not every ``gui`` value has a backend: ``gui="offscreen"`` is headless capture
with no widgets at all, and `backend_for` refuses it by name rather than
failing on a missing key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

if TYPE_CHECKING:
    from cellier.convenience.layout._shared import ControlSpec
    from cellier.gui._constants import GuiName
    from cellier.gui._protocol import WidgetView

#: A builder takes one ``ControlSpec``, the visual ids it drives, and the
#: controller, and returns a wired-able widget.  Qt builders additionally
#: accept a ``parent``; the backend supplies ``None`` and Qt reparents the
#: widget when it is added to a layout.
ControlBuilder = Callable[["ControlSpec", list, Any], "WidgetView"]


@runtime_checkable
class GuiBackend(Protocol):
    """The widget classes one toolkit provides."""

    #: The ``gui`` value this backend serves.
    name: str

    #: ``ControlSpec.kind`` -> constructor, for the controls that need a
    #: bespoke builder.  Single-field controls fall through to
    #: `field_widget`.
    builders: dict[str, ControlBuilder]

    def field_widget(self, spec: ControlSpec, visual_ids: list) -> WidgetView:
        """Build one of the single-field appearance controls."""
        ...

    def overlay_field_widget(self, spec: ControlSpec, overlay_ids: list) -> WidgetView:
        """Build one overlay control; ``spec.kind`` is the field path."""
        ...

    def render_panel(self, section: str, config: Any, **kwargs) -> WidgetView:
        """Build the panel for one render-config section."""
        ...

    def target_selector(
        self, labels: list[str], index: int = 0, *, title: str = "Visual"
    ) -> object:
        """Build the selector a controls dock shows over several visuals.

        Not a ``WidgetView``: it is local UI state with nothing on the bus.  It
        exposes ``widget``, a psygnal ``selected(int)``, ``set_choices(labels,
        index)``, ``select(index)`` and ``close()``.
        """
        ...

    def collapsible_section(
        self, title: str, widgets: list, *, expanded: bool = False
    ) -> object:
        """Build a titled section that shows or hides *widgets* when clicked.

        What a controls dock wraps each visual's controls in when presented as
        collapsible sections.  Not a ``WidgetView``: like the selector it is
        local UI state with nothing on the bus.  It exposes ``widget``,
        ``title``, ``expanded``, ``set_title(str)``, ``set_expanded(bool)`` and
        ``close()``.  *widgets* are backend widgets, stacked top to bottom.
        """
        ...

    def canvas_view(self, scene, canvas_view, axis_values: dict, **kwargs) -> object:
        """Wrap an **already-created** ``CanvasView`` in a toolkit widget.

        Takes a canvas rather than making one: creating the render surface is
        the render layer's job and forks on ``gui`` there
        (``render/canvas_view.py``), which is deliberately outside this seam.
        A backend wraps a canvas; it does not own one.
        """
        ...


class _QtBackend:
    """Qt widget classes."""

    name = "qt"

    @property
    def builders(self) -> dict[str, ControlBuilder]:
        from cellier.convenience.gui._appearance_widgets_qt import QT_BUILDERS

        return QT_BUILDERS

    def field_widget(self, spec: ControlSpec, visual_ids: list) -> WidgetView:
        """Build a single-field control from the shared table.

        ``parent=None`` is safe: every widget built here is added to a layout
        immediately, and Qt reparents it then.
        """
        from cellier.gui._appearance_fields import field_widget_class

        widget_class = field_widget_class(spec.kind, "qt")
        kwargs: dict[str, Any] = {"initial_value": spec.values["initial_value"]}
        if "choices" in spec.values:
            kwargs["choices"] = spec.values["choices"]
        return widget_class(visual_ids, parent=None, **kwargs)

    def target_selector(
        self, labels: list[str], index: int = 0, *, title: str = "Visual"
    ) -> object:
        from cellier.gui.qt._target_selector import QtTargetSelector

        return QtTargetSelector(labels, index, title=title)

    def collapsible_section(
        self, title: str, widgets: list, *, expanded: bool = False
    ) -> object:
        from cellier.convenience.layout._shared import APPEARANCE_DOCK_GAP_PX
        from cellier.gui.qt._collapsible_section import QtCollapsibleSection

        return QtCollapsibleSection(
            title, widgets, expanded=expanded, gap=APPEARANCE_DOCK_GAP_PX
        )

    def overlay_field_widget(self, spec: ControlSpec, overlay_ids: list) -> WidgetView:
        """Build one overlay control from ``OVERLAY_FIELD_WIDGETS``."""
        from cellier.gui._overlay_fields import overlay_field_widget_class

        widget_class = overlay_field_widget_class(spec.kind, "qt")
        kwargs: dict[str, Any] = {"initial_value": spec.values["initial_value"]}
        if "choices" in spec.values:
            kwargs["choices"] = spec.values["choices"]
        return widget_class(overlay_ids, parent=None, **kwargs)

    def render_panel(self, section: str, config: Any, **kwargs) -> WidgetView:
        from cellier.gui.qt.render import (
            QtAmbientOcclusionControls,
            QtOutlineControls,
            QtReduceResolutionControls,
            QtTemporalControls,
        )

        panel_types = {
            "outline": QtOutlineControls,
            "ambient_occlusion": QtAmbientOcclusionControls,
            "temporal": QtTemporalControls,
            "reduce_canvas_resolution_while_moving": QtReduceResolutionControls,
        }
        return panel_types[section](config, **kwargs)

    def canvas_view(self, scene, canvas_view, axis_values: dict, **kwargs) -> object:
        """Wrap the canvas in a ``QtCanvasWidget``.

        ``canvas_size`` is accepted and ignored: Qt sizes the canvas through
        its layout.
        """
        from cellier.gui.qt import QtCanvasWidget

        return QtCanvasWidget.from_scene_and_canvas(scene, canvas_view, axis_values)


class _AnywidgetBackend:
    """anywidget widget classes, shared by the Jupyter and marimo hosts."""

    name = "anywidget"

    @property
    def builders(self) -> dict[str, ControlBuilder]:
        from cellier.convenience.gui._appearance_widgets import ANYWIDGET_BUILDERS

        return ANYWIDGET_BUILDERS

    def field_widget(self, spec: ControlSpec, visual_ids: list) -> WidgetView:
        from cellier.gui._appearance_fields import field_widget_class

        widget_class = field_widget_class(spec.kind, "anywidget")
        kwargs: dict[str, Any] = {"initial_value": spec.values["initial_value"]}
        if "choices" in spec.values:
            kwargs["choices"] = spec.values["choices"]
        return widget_class(visual_ids, **kwargs)

    def target_selector(
        self, labels: list[str], index: int = 0, *, title: str = "Visual"
    ) -> object:
        from cellier.gui.anywidget._target_selector import AnywidgetTargetSelector

        return AnywidgetTargetSelector(labels, index, title=title)

    def collapsible_section(
        self, title: str, widgets: list, *, expanded: bool = False
    ) -> object:
        from cellier.convenience.layout._shared import APPEARANCE_DOCK_GAP_PX
        from cellier.gui.anywidget._collapsible_section import (
            AnywidgetCollapsibleSection,
        )

        return AnywidgetCollapsibleSection(
            title, widgets, expanded=expanded, gap=APPEARANCE_DOCK_GAP_PX
        )

    def overlay_field_widget(self, spec: ControlSpec, overlay_ids: list) -> WidgetView:
        """Build one overlay control from ``OVERLAY_FIELD_WIDGETS``."""
        from cellier.gui._overlay_fields import overlay_field_widget_class

        widget_class = overlay_field_widget_class(spec.kind, "anywidget")
        kwargs: dict[str, Any] = {"initial_value": spec.values["initial_value"]}
        if "choices" in spec.values:
            kwargs["choices"] = spec.values["choices"]
        return widget_class(overlay_ids, **kwargs)

    def render_panel(self, section: str, config: Any, **kwargs) -> WidgetView:
        from cellier.gui.anywidget.render import (
            AnywidgetAmbientOcclusionControls,
            AnywidgetOutlineControls,
            AnywidgetReduceResolutionControls,
            AnywidgetTemporalControls,
        )

        panel_types = {
            "outline": AnywidgetOutlineControls,
            "ambient_occlusion": AnywidgetAmbientOcclusionControls,
            "temporal": AnywidgetTemporalControls,
            "reduce_canvas_resolution_while_moving": (
                AnywidgetReduceResolutionControls
            ),
        }
        return panel_types[section](config, **kwargs)

    def canvas_view(self, scene, canvas_view, axis_values: dict, **kwargs) -> object:
        """Build the canvas + dims leaf pair."""
        from cellier.convenience.gui._canvas import AnywidgetCanvasView
        from cellier.gui.anywidget._dims_panel import AnywidgetDimsPanel

        def make_dims(toggle_axes: tuple | None = None) -> AnywidgetDimsPanel:
            return AnywidgetDimsPanel.from_scene(
                scene, axis_values, toggle_axes=toggle_axes
            )

        return AnywidgetCanvasView(
            canvas=canvas_view.widget,
            dims=make_dims(),
            canvas_size=kwargs.get("canvas_size") or (600, 600),
            canvas_view=canvas_view,
            make_dims=make_dims,
        )


class _TerminalBackend:
    """Textual widget classes."""

    name = "terminal"

    @property
    def builders(self) -> dict[str, ControlBuilder]:
        from cellier.convenience.gui._appearance_widgets_terminal import (
            TERMINAL_BUILDERS,
        )

        return TERMINAL_BUILDERS

    def field_widget(self, spec: ControlSpec, visual_ids: list) -> WidgetView:
        from cellier.gui._appearance_fields import field_widget_class

        widget_class = field_widget_class(spec.kind, "terminal")
        kwargs: dict[str, Any] = {"initial_value": spec.values["initial_value"]}
        if "choices" in spec.values:
            kwargs["choices"] = spec.values["choices"]
        return widget_class(visual_ids, **kwargs)

    def target_selector(
        self, labels: list[str], index: int = 0, *, title: str = "Visual"
    ) -> object:
        from cellier.gui.terminal._target_selector import TerminalTargetSelector

        return TerminalTargetSelector(labels, index, title=title)

    def collapsible_section(
        self, title: str, widgets: list, *, expanded: bool = False
    ) -> object:
        from cellier.gui.terminal._collapsible_section import (
            TerminalCollapsibleSection,
        )

        return TerminalCollapsibleSection(title, widgets, expanded=expanded)

    def overlay_field_widget(self, spec: ControlSpec, overlay_ids: list) -> WidgetView:
        """Build one overlay control from ``OVERLAY_FIELD_WIDGETS``."""
        from cellier.gui._overlay_fields import overlay_field_widget_class

        widget_class = overlay_field_widget_class(spec.kind, "terminal")
        kwargs: dict[str, Any] = {"initial_value": spec.values["initial_value"]}
        if "choices" in spec.values:
            kwargs["choices"] = spec.values["choices"]
        return widget_class(overlay_ids, **kwargs)

    def render_panel(self, section: str, config: Any, **kwargs) -> WidgetView:
        from cellier.gui.terminal.render import (
            TerminalAmbientOcclusionControls,
            TerminalOutlineControls,
            TerminalReduceResolutionControls,
            TerminalTemporalControls,
        )

        panel_types = {
            "outline": TerminalOutlineControls,
            "ambient_occlusion": TerminalAmbientOcclusionControls,
            "temporal": TerminalTemporalControls,
            "reduce_canvas_resolution_while_moving": TerminalReduceResolutionControls,
        }
        return panel_types[section](config, **kwargs)

    def canvas_view(self, scene, canvas_view, axis_values: dict, **kwargs) -> object:
        """Build the canvas and its dims control.

        ``canvas_size`` is accepted and ignored: the layout sizes the canvas.
        """
        from cellier.convenience.gui._canvas import TerminalCanvasView
        from cellier.gui.terminal._dims_panel import TerminalDimsControl

        def make_dims(toggle_axes: tuple | None = None) -> TerminalDimsControl:
            return TerminalDimsControl.from_scene(
                scene, axis_values, toggle_axes=toggle_axes
            )

        return TerminalCanvasView(
            canvas_view=canvas_view, dims=make_dims(), make_dims=make_dims
        )


QT_BACKEND = _QtBackend()
ANYWIDGET_BACKEND = _AnywidgetBackend()
TERMINAL_BACKEND = _TerminalBackend()

_BACKENDS: dict[str, GuiBackend] = {
    QT_BACKEND.name: QT_BACKEND,
    ANYWIDGET_BACKEND.name: ANYWIDGET_BACKEND,
    TERMINAL_BACKEND.name: TERMINAL_BACKEND,
}


def backend_for(
    gui: GuiName, *, lacks: str = "widgets", what: str = "gui"
) -> GuiBackend:
    """Return the backend serving *gui*.

    Parameters
    ----------
    gui :
        The viewer's ``gui`` value.
    lacks :
        What ``"offscreen"`` has none of, phrased for the caller -- an
        embeddable widget when a builder asks, a window when ``run`` does.
        The advice that follows is the same either way, so only the lead
        varies: a reader who called ``build_canvas_widget`` should not be told
        about windows, and a reader who called ``run`` should not be told
        about embeddable widgets.
    what :
        How to name the offending argument in the unknown-value message,
        e.g. ``"viewer.gui"``.

    Raises
    ------
    ValueError
        For ``"offscreen"``, which has no widgets by design, and for any
        unrecognised name.  A backend-less ``gui`` is a supported state, so it
        is refused by name rather than as a missing key.
    """
    try:
        return _BACKENDS[gui]
    except KeyError:
        if gui == "offscreen":
            raise ValueError(
                f"gui='offscreen' has {lacks}. Offscreen viewers are for "
                "headless capture: call viewer.screenshot() directly."
            ) from None
        raise ValueError(
            f"Unknown {what} {gui!r}. Expected one of {sorted(_BACKENDS)}."
        ) from None
