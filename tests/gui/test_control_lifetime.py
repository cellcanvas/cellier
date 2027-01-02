"""How long a control lives, on both toolkits.

A control connected to a controller works for as long as its element is on
screen, also when nobody else holds the control: the event bus does, through
the control's own handlers.  Once closed it must go away.  Nothing fails when
it does not, so the release is pinned here with weak references.
"""

from __future__ import annotations

import gc
import weakref
from uuid import uuid4

import pytest

from cellier.controller import CellierController
from cellier.gui._axis_values import ContinuousAxisValues
from cellier.gui._clipping_planes import new_row
from cellier.gui._image_controls import image_control_values
from cellier.visuals import (
    GeometryLodConfig,
    ImageVisual,
    InMemoryImageChannelAppearance,
    MeshSectionConfig,
    ProgressiveLoadingConfig,
    RenderPlane,
)
from cellier.visuals._graph_memory import TrailConfig
from tests._terminal_case import TERMINAL

pytest.importorskip("superqt")
pytest.importorskip("anywidget")

_AXES = ("z", "y", "x")
_BOX = [[0.0, 9.0]] * 3


def _image_values():
    visual = ImageVisual(
        name="image",
        data_store_id="store",
        channel_axis=0,
        channels={0: InMemoryImageChannelAppearance()},
    )
    return image_control_values(
        visual,
        fields=["visible", "color_map", "clim", "opacity", "render_mode"],
        clim_range=(0.0, 1.0),
    )


def _splat_model():
    from tests.gui.test_gaussian_splat_controls import _model

    return _model()


def _dims(toolkit):
    shared = {
        "scene_id": uuid4(),
        "axis_values": {i: ContinuousAxisValues(min=0, max=9) for i in range(3)},
        "axis_labels": dict(enumerate(_AXES)),
        "axes_2d": (1, 2),
        "axes_3d": (0, 1, 2),
    }
    if toolkit == "qt":
        from cellier.gui.qt import QtDimsControl

        return QtDimsControl(**shared)
    if toolkit == "terminal":
        from cellier.gui.terminal._dims_panel import TerminalDimsControl

        return TerminalDimsControl(**shared)
    from cellier.gui.anywidget import AnywidgetDimsPanel

    return AnywidgetDimsPanel(
        **shared, slice_indices={0: 0.0, 1: 0.0, 2: 0.0}, displayed_axes=(1, 2)
    )


def _render_planes_arguments():
    world, axes = uuid4(), [uuid4() for _ in _AXES]
    plane = RenderPlane(
        coordinate_system=world,
        axes=tuple(axes),
        origin=(3.0, 4.0, 5.0),
        in_plane_axis_0=(0.0, 1.0, 0.0),
        in_plane_axis_1=(0.0, 0.0, 1.0),
    )
    return {
        "coordinate_system": world,
        "axis_ids": [str(axis) for axis in axes],
        "axis_names": _AXES,
        "bounds": _BOX,
        "planes": [plane],
    }


#: The plane panels get a plane: each of its rows has slots of its own.
#: Class name without its toolkit prefix -> the arguments after the visual id.
_PANELS = {
    "VisibleToggle": lambda: ((), {}),
    "OpacitySlider": lambda: ((), {}),
    "UniformColorPicker": lambda: ((), {}),
    "SideCombo": lambda: ((), {}),
    "AABBWidget": lambda: ((), {}),
    "TrailControls": lambda: (([(0, "t")], {0: TrailConfig()}), {}),
    "LevelOfDetailControls": lambda: ((), {}),
    "ImageControls": lambda: ((_image_values(),), {}),
    "LoadingIndicator": lambda: ((), {}),
    "LoadingConfigControls": lambda: (
        (),
        {"loading": ProgressiveLoadingConfig().model_dump()},
    ),
    "LodConfigControls": lambda: ((), {"lod": GeometryLodConfig().model_dump()}),
    "MeshSectionControls": lambda: (
        (),
        {"section": MeshSectionConfig().model_dump()},
    ),
    "ClippingPlanesControls": lambda: (
        (),
        {
            "coordinate_system": uuid4(),
            "axis_names": _AXES,
            "bounds": _BOX,
            "planes": [new_row(_AXES, _BOX)],
        },
    ),
    "RenderPlanesControls": lambda: ((), _render_planes_arguments()),
    "GaussianSplatControls": lambda: ((_splat_model(),), {}),
}


def _build(kind, toolkit):
    if kind == "dims":
        return _dims(toolkit)
    if toolkit == "qt":
        import cellier.gui.qt.visuals as module

        name = f"Qt{kind}"
    elif toolkit == "terminal":
        import cellier.gui.terminal.visuals as module

        name = f"Terminal{kind}"
    else:
        import cellier.gui.anywidget.visuals as module

        name = f"Anywidget{kind}"
    args, kwargs = _PANELS[kind]()
    return getattr(module, name)(uuid4(), *args, **kwargs)


def _connected(controller, kind, toolkit):
    control = _build(kind, toolkit)
    controller.connect_widget(control, subscription_specs=control.subscription_specs())
    return control


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
@pytest.mark.parametrize("kind", ["dims", *_PANELS])
def test_a_connected_control_outlives_its_last_reference(qtbot, kind, toolkit):
    """A program may keep only the element, or nothing."""
    controller = CellierController(gui="offscreen")
    control = _connected(controller, kind, toolkit)
    alive = weakref.ref(control)
    element = control.widget

    del control
    gc.collect()

    assert alive() is not None
    alive().close()
    del element


@pytest.mark.parametrize("toolkit", ["qt", TERMINAL])
@pytest.mark.parametrize("kind", ["dims", *_PANELS])
def test_a_closed_control_is_freed(qtbot, kind, toolkit):
    """Not anywidget: it holds every widget that reads its JS from a file."""
    controller = CellierController(gui="offscreen")
    control = _connected(controller, kind, toolkit)
    alive = weakref.ref(control)

    control.close()
    del control
    gc.collect()

    assert alive() is None
