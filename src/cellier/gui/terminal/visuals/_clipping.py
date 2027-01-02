"""The clipping planes of a visual, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._clipping_planes import CLIPPING_PLANES_TITLE, ClippingPlanesEditor
from cellier.gui.terminal._row import discard
from cellier.gui.terminal.visuals._planes import PlaneList

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui._clipping_planes import ClippingPlaneGizmoTarget
    from cellier.gui.terminal.visuals._planes import PlaneRows


class TerminalClippingPlanesControls:
    """A visual's clipping planes: a section per plane, and an add button.

    The terminal's twin of ``QtClippingPlanesControls``.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals edited together.
    coordinate_system : UUID or str
        The level-0 data coordinate system of the store they read.
    axis_names : Sequence[str]
        The data axis names, in order.
    bounds : Sequence[Sequence[float]]
        ``(low, high)`` of the data on each axis.
    planes : Sequence[Mapping[str, Any]]
        One row per plane, as ``rows_from_planes`` makes them.
    data_store_id, bounds_source
        The store, and what reads its bounds: the positions follow its extent.
    gizmo_target, gizmo_plane, gizmo_blocked
        What ``get_clipping_plane_gizmo_data`` gives.  Without a target there
        is no gizmo button.
    title : str or None
        The name above the planes.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = CLIPPING_PLANES_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        coordinate_system: UUID | str,
        axis_names: Sequence[str],
        bounds: Sequence[Sequence[float]],
        planes: Sequence[Mapping[str, Any]] = (),
        data_store_id: UUID | str | None = None,
        bounds_source: Callable[[], Sequence[Sequence[float]]] | None = None,
        gizmo_target: ClippingPlaneGizmoTarget | None = None,
        gizmo_plane: str | None = None,
        gizmo_blocked: Callable[[str], str] | None = None,
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = ClippingPlanesEditor(
            normalize_visual_ids(visual_id),
            coordinate_system,
            axis_names,
            bounds,
            planes,
            self.widget_id,
            self.changed.emit,
            self._show,
            data_store_id=data_store_id,
            bounds_source=bounds_source,
            gizmo_target=gizmo_target,
            gizmo_plane=gizmo_plane,
            gizmo_blocked=gizmo_blocked,
        )
        self._list = PlaneList(
            self.DEFAULT_TITLE if title is None else title, self._editor, drawn=False
        )
        self._show(self._editor.rows, "")

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._list.widget

    @property
    def planes(self) -> list[dict[str, Any]]:
        """The rows as last reported by the model."""
        return [dict(row) for row in self._editor.rows]

    @property
    def editor(self) -> ClippingPlanesEditor:
        """The toolkit-neutral half (for tests and scripting)."""
        return self._editor

    @property
    def error(self) -> str:
        """The reason the last edit was refused, or ""."""
        return self._list.error.text

    @property
    def add_row(self) -> Widget:
        """The button that adds a plane."""
        return self._list.add_row

    def _row(self, index: int) -> PlaneRows:
        """The rows of plane *index* (for tests)."""
        return self._list.planes[index]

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
        self._list.show(error)
