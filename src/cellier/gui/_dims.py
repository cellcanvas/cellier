"""Shared dims-panel logic, used by both GUI backends.

`DimsEditor` is the half of a dims control that is the same in every toolkit:
what it sends, what it hears, and the 2D/3D toggle.

The 2D/3D toggle has to hand the slicer an index for every axis it is about
to hide.  Where those indices come from is one question with one answer, and
answering it twice is what let the two front ends drift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cellier._weak_callback import weak_callback
from cellier.events import (
    DimsChangedEvent,
    DimsInteractionUpdateEvent,
    DimsUpdateEvent,
    SliderAxesChangedEvent,
    SubscriptionSpec,
)
from cellier.gui._axis_values import DiscreteAxisValues, nearest_value_index

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from cellier.gui._axis_values import AxisValues


class DisplayedAxesMemory:
    """The displayed axes the 2D/3D toggle goes back to.

    The toggle used to switch between two fixed sets, the last two and the
    last three world axes, whatever the scene had been showing.  This records
    the last 2D set and the last 3D set a dims widget has seen, so a round
    trip returns to where it started.  The two sets given at construction are
    used for a mode the scene has not shown yet.

    The memory belongs to the widget, not to the dims model: nothing is
    saved with the scene.

    Parameters
    ----------
    axes_2d : tuple of int
        The 2D displayed axes to use until a 2D set has been seen.
    axes_3d : tuple of int
        The 3D displayed axes to use until a 3D set has been seen.
    """

    def __init__(self, axes_2d: Sequence[int], axes_3d: Sequence[int]) -> None:
        self._default_2d = tuple(int(axis) for axis in axes_2d)
        self._default_3d = tuple(int(axis) for axis in axes_3d)
        self._seen_2d: tuple[int, ...] | None = None
        self._seen_3d: tuple[int, ...] | None = None

    @property
    def axes_2d(self) -> tuple[int, ...]:
        """The last 2D set seen, or the default."""
        return self._default_2d if self._seen_2d is None else self._seen_2d

    @property
    def axes_3d(self) -> tuple[int, ...]:
        """The last 3D set seen, or the default."""
        return self._default_3d if self._seen_3d is None else self._seen_3d

    def observe(self, displayed: Sequence[int]) -> None:
        """Record *displayed* as the last set seen of its rank.

        The order is kept: ``(0, 1)`` and ``(1, 0)`` display transposed, and
        the toggle returns to the one the scene showed.  A set that is
        neither 2D nor 3D is ignored.
        """
        axes = tuple(int(axis) for axis in displayed)
        if len(axes) == 2:
            self._seen_2d = axes
        elif len(axes) == 3:
            self._seen_3d = axes

    def toggle_target(self, current: Sequence[int]) -> tuple[int, ...]:
        """The displayed axes the toggle moves to from *current*.

        From 2D it is the remembered 3D set.  From 3D it is the remembered
        2D set when every one of its axes is in *current*; otherwise the
        default 2D set under the same condition, and otherwise the last two
        of *current* in world order.  The condition keeps an axis that the
        3D view is not showing (time, in a ``(t, z, y, x)`` scene) from
        coming back on screen by way of the toggle.
        """
        axes = tuple(int(axis) for axis in current)
        if len(axes) != 3:
            return self.axes_3d
        for candidate in (self._seen_2d, self._default_2d):
            if candidate is not None and set(candidate) <= set(axes):
                return candidate
        return tuple(sorted(axes)[-2:])


def toggle_label(displayed_axes: Sequence[int]) -> str:
    """The toggle button's text: the mode it switches to."""
    return "Switch to 2D" if len(displayed_axes) == 3 else "Switch to 3D"


class DimsEditor:
    """The toolkit-neutral half of a dims control.

    Holds the displayed axes, what the 2D/3D toggle goes back to, and whether
    a slider drag is open.  Sends the control's edits and tells it what to
    show.  Holding a drag back to one event per ``DIMS_SLIDER_THROTTLE_MS`` is
    the control's own work, as each toolkit has its own timers.

    The three *show* callbacks are held weakly.  The control holds the editor,
    and a cycle between the two would keep a closed Qt control in memory.

    Parameters
    ----------
    scene_id : UUID
        The scene whose dims the control edits.
    displayed_axes : Sequence[int]
        The axes the scene displays now.
    toggle_axes : tuple or None
        ``(axes_2d, axes_3d)``: the sets the 2D/3D toggle uses for a mode the
        scene has not shown yet.  ``None`` for a control without a toggle.
    source_id : UUID
        The widget's id, stamped on each edit.
    emit : Callable[[Any], None]
        Sends an edit (the widget's ``changed.emit``).
    show_positions : Callable[[Mapping[int, float], Mapping[int, float]], None]
        Shows slice positions and half-thicknesses, both by world axis.  An
        axis missing from the first keeps its position; one missing from the
        second has none.
    show_displayed : Callable[[tuple[int, ...]], None]
        Hides the sliders of these axes, and labels the toggle
        (`toggle_label`).
    show_slider_axes : Callable[[tuple[int, ...]], None]
        Takes the axes that get a slider when not displayed.
    """

    def __init__(
        self,
        scene_id: UUID,
        displayed_axes: Sequence[int],
        toggle_axes: tuple[Sequence[int], Sequence[int]] | None,
        source_id: UUID,
        emit: Callable[[Any], None],
        show_positions: Callable[[Mapping[int, float], Mapping[int, float]], None],
        show_displayed: Callable[[tuple[int, ...]], None],
        show_slider_axes: Callable[[tuple[int, ...]], None],
    ) -> None:
        self.scene_id = scene_id
        self.displayed_axes: tuple[int, ...] = tuple(displayed_axes)
        self.dragging = False
        self._source_id = source_id
        self._emit = emit
        self._show_positions = weak_callback(show_positions)
        self._show_displayed = weak_callback(show_displayed)
        self._show_slider_axes = weak_callback(show_slider_axes)
        self._memory: DisplayedAxesMemory | None = None
        if toggle_axes is not None:
            self._memory = DisplayedAxesMemory(*toggle_axes)
            self._memory.observe(self.displayed_axes)
        # The displayed axes the model last reported while a toggle's emit was
        # in flight, or ``None`` if it reported none; see ``toggle``.
        self._reported: tuple[int, ...] | None = None

    @property
    def has_toggle(self) -> bool:
        """Whether the control offers a 2D/3D toggle."""
        return self._memory is not None

    @property
    def toggle_axes(self) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """``(axes_2d, axes_3d)`` the toggle goes between now, if there is one.

        Hand it to the control that replaces this one, which then goes back to
        the axes this one showed.
        """
        memory = self._memory
        return None if memory is None else (memory.axes_2d, memory.axes_3d)

    def subscription_specs(
        self,
        on_changed: Callable[[DimsChangedEvent], None],
        on_slider_axes_changed: Callable[[SliderAxesChangedEvent], None],
    ) -> list[SubscriptionSpec]:
        """The inbound subscriptions of a dims control, both by scene.

        Both handlers are the widget's own methods, passing the event to the
        editor's method of the same name: the bus keeps a control alive
        through them (see `FieldEditor.subscription_specs`).
        """
        return [
            SubscriptionSpec(
                event_type=DimsChangedEvent,
                handler=on_changed,
                entity_id=self.scene_id,
            ),
            SubscriptionSpec(
                event_type=SliderAxesChangedEvent,
                handler=on_slider_axes_changed,
                entity_id=self.scene_id,
            ),
        ]

    # -- widget -> model ------------------------------------------------------

    def begin_drag(self) -> None:
        """A slider was pressed: open a dims interaction scope.

        The press may come after the first tick.  Nothing depends on the
        order: slider ticks are interactive with or without a scope.
        """
        if not self.dragging:
            self.dragging = True
            self._emit_phase("begin")

    def end_drag(self) -> None:
        """The slider was released: close the scope, if one is open.

        Send the final position first.  The end plans in full, and a position
        that lands after it would start a new scrub.
        """
        if self.dragging:
            self.dragging = False
            self._emit_phase("end")

    def _emit_phase(self, phase: str) -> None:
        self._emit(
            DimsInteractionUpdateEvent(
                source_id=self._source_id, scene_id=self.scene_id, phase=phase
            )
        )

    def set_positions(self, positions: Mapping[int, float]) -> None:
        """Send the slice positions of the axes that moved, as a scrub tick.

        Only the axes that moved: the controller merges.
        """
        if not positions:
            return
        self._emit(
            DimsUpdateEvent(
                source_id=self._source_id,
                scene_id=self.scene_id,
                slice_indices=dict(positions),
                displayed_axes=None,
                interactive=True,
            )
        )

    def set_thickness(
        self, thickness: Mapping[int, float], *, interactive: bool
    ) -> None:
        """Send half-thicknesses, in world units.

        Parameters
        ----------
        thickness : Mapping[int, float]
            The axes that changed: the controller merges.
        interactive : bool
            A step (an arrow, the wheel) is a tick of a drag; a typed value is
            a jump.
        """
        if not thickness:
            return
        self._emit(
            DimsUpdateEvent(
                source_id=self._source_id,
                scene_id=self.scene_id,
                slice_indices=None,
                displayed_axes=None,
                interactive=interactive,
                thickness=dict(thickness),
            )
        )

    def toggle(self) -> None:
        """Switch between 2D and 3D; go back if the controller refuses.

        Only the displayed axes are sent: every axis keeps its slice position
        in the model whatever is displayed, so there is nothing to restore.
        The control is switched *before* the emit, so it stays right when a
        handler downstream of the change fails.
        """
        if self._memory is None:
            return
        previous = self.displayed_axes
        target = self._memory.toggle_target(previous)
        self._apply_displayed(target)
        self._reported = None
        try:
            self._emit(
                DimsUpdateEvent(
                    source_id=self._source_id,
                    scene_id=self.scene_id,
                    slice_indices=None,
                    displayed_axes=tuple(target),
                )
            )
        except Exception:
            # Refused before the model changed (a composited axis cannot be
            # displayed): go back.  Changed and then a later handler raised:
            # keep what the model reported.
            self._apply_displayed(
                previous if self._reported is None else self._reported
            )
            raise

    # -- model -> widget ------------------------------------------------------

    def on_changed(self, event: DimsChangedEvent) -> None:
        """The scene's dims changed (by this control or anything else)."""
        selection = event.dims_state.selection
        displayed = tuple(selection.displayed_axes)
        self._reported = displayed
        # Slider values are skipped on our own echo: a drag has moved on
        # since it sent them.  The positions ride on the event rather than on
        # ``dims_state``: the render layer takes the region instead, but a
        # slider that something else moved still has to resync.
        if event.source_id != self._source_id:
            thickness = getattr(selection, "thickness", None) or {}
            self._show_positions(event.slice_indices, thickness)
        # The displayed axes are applied even from our own echo: the event is
        # the model's state, and applying it twice is harmless.
        self._apply_displayed(displayed)

    def on_slider_axes_changed(self, event: SliderAxesChangedEvent) -> None:
        """The axes that get a slider changed."""
        self._show_slider_axes(tuple(event.slider_axes))

    def _apply_displayed(self, displayed_axes: Sequence[int]) -> None:
        """Show *displayed_axes*, and remember them as their mode's last set."""
        self.displayed_axes = tuple(displayed_axes)
        if self._memory is not None:
            self._memory.observe(self.displayed_axes)
        self._show_displayed(self.displayed_axes)


def default_toggle_axes(
    displayed: Sequence[int], axis_types: Sequence[str]
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """The 2D and 3D sets a toggle starts with, given what a scene displays.

    The set of the scene's own rank is *displayed*.  The other is a default
    and nothing more: it is replaced as soon as the scene shows that mode
    (`DisplayedAxesMemory`), so a user who wants something else states
    it by starting in that mode or by setting the displayed axes while in it.

    - 2D displayed: the 3D set is those axes plus one more, in world order.
      The added axis is the last remaining ``"space"`` axis in world order,
      and when no space axis remains, the last remaining axis of any type.
      The type decides between candidates and never rejects an axis.
    - 3D displayed: the 2D set is the last two of those axes in world order.

    Parameters
    ----------
    displayed : sequence of int
        The scene's displayed axes, in display order.
    axis_types : sequence of str
        The ``axis_type`` of every world axis, in world order.

    Returns
    -------
    tuple or None
        ``(axes_2d, axes_3d)``.  ``None`` when there is no other mode to
        offer: 2D displayed with no axis left to add, or a displayed set
        that is neither 2D nor 3D.
    """
    axes = tuple(int(axis) for axis in displayed)
    if len(axes) == 3:
        return tuple(sorted(axes)[-2:]), axes
    if len(axes) != 2:
        return None
    remaining = [axis for axis in range(len(axis_types)) if axis not in axes]
    if not remaining:
        return None
    spatial = [axis for axis in remaining if axis_types[axis] == "space"]
    added = spatial[-1] if spatial else remaining[-1]
    return axes, tuple(sorted((*axes, added)))


def scene_toggle_axes(
    scene: object,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """``(axes_2d, axes_3d)`` for a dims widget built from *scene*.

    Both are ``None`` when the widget offers no toggle.  The toggle is
    offered only when the *scene* says it can render both ways.  An
    OrthoViewer panel declares exactly one mode -- three slice views and one
    volume -- so offering to switch it put the scene into a mode it was
    never configured for: the reslice produced no geometry, the scene had no
    bounds, and the panel went blank.  A plain ``Viewer`` declares both, so
    its toggle is unaffected.
    """
    modes = {str(mode) for mode in getattr(scene, "render_modes", ())}
    if not {"2d", "3d"} <= modes:
        return None, None
    axes = scene.dims.world_coordinate_system.axes
    displayed = getattr(scene.dims.selection, "displayed_axes", ())
    pair = default_toggle_axes(displayed, [axis.axis_type for axis in axes])
    return (None, None) if pair is None else pair


def initial_slice_indices(
    selection: object, axis_values: Mapping[int, AxisValues]
) -> dict[int, float]:
    """Return a slider value for **every** axis in *axis_values*.

    The scene's own value wins.  A scene holds a position for every axis,
    displayed ones included, so the fallback below only matters for a
    selection built without one -- a panel constructed by hand.  Such an axis
    is seeded to the middle of its range, matching what
    ``OrthoViewer.center_slices`` picks and what a reader expects the first
    slice of a volume to be.

    Seeding to the axis *minimum* instead, which is what a Qt slider does when
    nothing sets it, lands the first 2D view on the edge of the volume: often
    blank, and never the slice anyone wanted.

    A discrete axis is different: it has no meaningful middle, and a
    channel axis's midpoint is a tie between two channels.  It starts on its
    **first** value, and a value the scene already holds is moved to the
    nearest listed value so the slider and the renderer agree.

    Parameters
    ----------
    selection :
        The scene's ``AxisAlignedSelection``; its ``slice_indices`` are used
        where present.
    axis_values :
        Axis index to that axis's slider values.  Its keys define which axes
        get an index.

    Returns
    -------
    dict[int, float]
        One entry per axis in *axis_values*.  World positions, not voxel
        indices: a slice position is a float, so the midpoint is not
        rounded and a fine axis's odd-numbered planes are reachable.
    """
    known = {
        int(axis): float(value)
        for axis, value in getattr(selection, "slice_indices", {}).items()
    }
    seeded: dict[int, float] = {}
    for axis, spec in axis_values.items():
        axis = int(axis)
        if isinstance(spec, DiscreteAxisValues):
            if axis in known:
                seeded[axis] = spec.values[
                    nearest_value_index(spec.values, known[axis])
                ]
            else:
                seeded[axis] = spec.values[0]
            continue
        if axis in known:
            seeded[axis] = known[axis]
            continue
        seeded[axis] = (spec.min + spec.max) / 2.0
    return seeded


def thickness_axes(scene: object) -> tuple[int, ...]:
    """The world axes of *scene* whose slider row gets a thickness box.

    Every axis except a channel axis: a thickness is a depth in world units,
    and a channel axis has none.

    Parameters
    ----------
    scene :
        The live ``Scene``.

    Returns
    -------
    tuple[int, ...]
        World axis indices, ascending.
    """
    axes = scene.dims.world_coordinate_system.axes
    return tuple(
        index for index, axis in enumerate(axes) if axis.axis_type != "channel"
    )
