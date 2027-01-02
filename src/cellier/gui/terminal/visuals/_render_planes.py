"""The render planes of a visual, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._render_planes import RENDER_PLANES_TITLE, RenderPlanesEditor
from cellier.gui.terminal._row import discard
from cellier.gui.terminal.visuals._planes import PlaneList

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui._render_planes import RenderPlaneGizmoTarget
    from cellier.gui.terminal.visuals._planes import PlaneRows


class TerminalRenderPlanesControls:
    """A visual's render planes: a section per plane, and an add button.

    The terminal's twin of ``QtRenderPlanesControls``.  While the planes are
    not drawn the control says why, and does nothing.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals edited together.
    coordinate_system : UUID or str
        The scene's world coordinate system.
    axis_ids, axis_names : Sequence[str]
        The world axes, in order.
    planes : Sequence[RenderPlane]
        The visual's ``render_planes``.
    displayed_axes, bounds, state_source, scene_id, data_store_id
        What ``get_render_planes_data_from_visual`` gives.
    gizmo_target, gizmo_plane, gizmo_blocked
        What ``get_render_plane_gizmo_data`` gives.  Without a target there is
        no gizmo button.
    title : str or None
        The name above the planes.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = RENDER_PLANES_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        coordinate_system: UUID | str,
        axis_ids: Sequence[str],
        axis_names: Sequence[str],
        planes: Sequence[Any] = (),
        displayed_axes: Sequence[str] | None = None,
        bounds: Sequence[Sequence[float]] | None = None,
        state_source: Callable[[], Mapping[str, Any]] | None = None,
        scene_id: UUID | str | None = None,
        data_store_id: UUID | str | None = None,
        gizmo_target: RenderPlaneGizmoTarget | None = None,
        gizmo_plane: str | None = None,
        gizmo_blocked: Callable[[str], str] | None = None,
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = RenderPlanesEditor(
            normalize_visual_ids(visual_id),
            coordinate_system,
            axis_ids,
            axis_names,
            planes,
            self.widget_id,
            self.changed.emit,
            self._show,
            displayed_axes=displayed_axes,
            bounds=bounds,
            state_source=state_source,
            scene_id=scene_id,
            data_store_id=data_store_id,
            gizmo_target=gizmo_target,
            gizmo_plane=gizmo_plane,
            gizmo_blocked=gizmo_blocked,
        )
        self._list = PlaneList(
            self.DEFAULT_TITLE if title is None else title, self._editor, drawn=True
        )
        self._show(self._editor.rows, "")

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._list.widget

    @property
    def planes(self) -> list[dict[str, Any]]:
        """The rows as last reported by the model."""
        return self._editor.rows

    @property
    def editor(self) -> RenderPlanesEditor:
        """The toolkit-neutral half (for tests and scripting)."""
        return self._editor

    @property
    def error(self) -> str:
        """The reason the last edit was refused, or ""."""
        return self._list.error.text

    @property
    def blocked(self) -> str:
        """Why the control does nothing now, or ""."""
        return self._editor.blocked

    @property
    def add_row(self) -> Widget:
        """The button that adds a plane."""
        return self._list.add_row

    def _row(self, index: int) -> PlaneRows:
        """The rows of plane *index* (for tests)."""
        return self._list.planes[index]

    def refresh(self) -> None:
        """Read the scene's state again (whether the planes are drawn)."""
        self._editor.refresh()

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self.widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """What the control follows on the bus (see the editor)."""
        return self._editor.subscription_specs()

    def _show(self, _rows: list[dict[str, Any]], error: str) -> None:
        self._list.show(
            error, blocked=self._editor.blocked, can_add=self._editor.can_add
        )
