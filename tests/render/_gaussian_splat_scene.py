"""Small localization scenes, for the pixel tests and their stored reference."""

from __future__ import annotations

import asyncio

import numpy as np
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.controller import CellierController
from cellier.convenience.capture import _fit_cameras, _wait_until_loaded
from cellier.data import ChannelColumn, DownsampledAxis, SlicedAxis, build_levels
from cellier.render._splats import FIXED_SCALE
from cellier.transform import AffineTransform, Axis, Plane
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    MultiscaleGaussianSplatAppearance,
    MultiscaleGaussianSplatVisual,
)
from cellier.visuals._clipping import ClippingPlane

#: Canvas, physical pixels.
SIZE = (32, 24)

WORLD = [("t", "time"), ("z", "space"), ("y", "space"), ("x", "space")]

#: Data to world: another scale on each axis, and a shift.
SCALE = (1.0, 2.0, 1.0, 0.5)
SHIFT = (0.0, 30.0, -400.0, 1000.0)

#: ``half thickness`` is in world units; the clip is ``(normal, offset)`` on
#: the data axes; a ``level`` is 0-based.
CASES: dict[str, dict] = {
    "3d": {"displayed": ("z", "y", "x"), "level": 0},
    "3d_merged": {"displayed": ("z", "y", "x"), "level": 2},
    "3d_clip": {
        "displayed": ("z", "y", "x"),
        "level": 0,
        "clip": ((0.0, 1.0, 0.5, -0.25), -960.0),
    },
    "2d_full": {"displayed": ("y", "x"), "level": 0},
    "2d_merged": {"displayed": ("y", "x"), "level": 2},
    "2d_slab": {
        "displayed": ("y", "x"),
        "level": 0,
        "slab": ("z", 60.0, 25.0),
    },
    "2d_slab_sideways": {
        "displayed": ("z", "x"),
        "level": 0,
        "slab": ("y", -380.0, 20.0),
        "extra_sigma": (4.0, 3.0, 2.0),
    },
}


def table(n: int = 60, seed: int = 5) -> dict[str, np.ndarray]:
    """Rows over two steps and two channels, larger than a pixel."""
    rng = np.random.default_rng(seed)
    return {
        "t": rng.integers(0, 2, n),
        "z": rng.normal(15, 12, n),
        "y": rng.normal(20, 25, n),
        "x": rng.normal(4000, 60, n),
        "sz": rng.uniform(2, 6, n),
        "sy": rng.uniform(3, 9, n),
        "sx": rng.uniform(5, 15, n),
        "channel": rng.integers(0, 2, n),
        "photons": rng.uniform(100, 1000, n),
    }


def axes() -> tuple:
    """The store's axes."""

    def space(name, cell):
        return DownsampledAxis(
            Axis(name=name, axis_type="space"),
            column=name,
            first_cell=cell,
            sigma=f"s{name}",
        )

    return (
        SlicedAxis(
            Axis(name="t", axis_type="time", sampling="discrete"),
            column="t",
            values=(0.0, 1.0),
        ),
        space("z", 8.0),
        space("y", 16.0),
        space("x", 32.0),
    )


def store(source=None, **kwargs):
    """`table` in RAM, with its levels."""
    return build_levels(
        table() if source is None else source,
        None,
        axes=axes(),
        channel=ChannelColumn("channel", names=("a", "b")),
        attributes=("photons",),
        block_size=16,
        **kwargs,
    )


class GaussianSplatScene:
    """One visual on one offscreen canvas.

    Parameters
    ----------
    displayed : tuple[str, ...]
        The displayed axes.
    data : store or None
        ``None`` is `store`.
    size : tuple[int, int]
        Of the canvas.
    clip : tuple or None
        ``(normal, offset)`` of a clipping plane.
    slab : tuple or None
        ``(axis, position, half thickness)``: draws ``"slab"``.
    """

    def __init__(
        self,
        displayed,
        data=None,
        *,
        size=SIZE,
        clip=None,
        slab=None,
        channels=None,
        transform=...,
        appearance=None,
        fit=True,
        **kwargs,
    ) -> None:
        self.store = store() if data is None else data
        self.controller = CellierController(gui="offscreen")
        scene = self.controller.add_scene(
            coordinate_system=WORLD, displayed_axes=displayed, name="scene"
        )
        self.scene_id = scene.id
        if transform is ...:
            matrix = np.diag((*SCALE, 1.0))
            matrix[:-1, -1] = SHIFT
            transform = matrix
        if isinstance(transform, np.ndarray):
            transform = bind(self.store, scene, transform)
        appearance = dict(appearance or {})
        if slab is not None:
            axis = [name for name, _ in WORLD].index(slab[0])
            self.controller.update_thickness(scene.id, {axis: slab[2]})
            self.controller.update_slice_indices(scene.id, {axis: slab[1]})
            appearance["depth_projection"] = "slab"
        self.visual: MultiscaleGaussianSplatVisual = (
            self.controller.add_gaussian_splat_multiscale(
                self.store,
                scene.id,
                channels
                or {
                    0: GaussianSplatChannelAppearance(
                        contrast_limits=(0.0, 0.01), color="#ff0000"
                    ),
                    1: GaussianSplatChannelAppearance(
                        contrast_limits=(0.0, 0.01), color="#00ff00"
                    ),
                },
                appearance=MultiscaleGaussianSplatAppearance(**appearance),
                transform=transform,
                **kwargs,
            )
        )
        if clip is not None:
            self.visual.clipping_planes = (clipping_plane(self.store, *clip),)
        self.controller.add_canvas(scene_id=scene.id, canvas_size=size)
        self.canvas_id = self.controller.get_canvas_ids(scene.id)[0]
        self.view = self.controller.get_canvas_view(self.canvas_id)
        self.view._renderer.pixel_scale = 1
        self.load(fit=fit)

    @property
    def gfx(self):
        """The render visual."""
        scene = self.controller._render_manager._scenes[self.scene_id]
        return scene.get_visual(self.visual.id)

    def load(self, *, fit: bool = False, reslice: bool = True) -> None:
        """Load what the view wants, to the end."""

        async def go():
            if fit:
                _fit_cameras(self.controller)
            if reslice:
                self.controller.reslice_all()
            await _wait_until_loaded(self.controller)

        asyncio.run(go())

    def draw(self) -> np.ndarray:
        """A frame's rgb."""
        return np.asarray(self.view.widget.draw())[..., :3].astype(int)

    @property
    def matrix(self) -> np.ndarray:
        """Data frame to clip coordinates, in the last frame."""
        return self.view._renderer._splat_draws[0].clip_from_data

    def accumulation(self) -> np.ndarray:
        """``(slot, y, x)`` localizations per pixel, of the last frame."""
        renderer = self.view._renderer
        width, height = renderer._blender.size
        raw = get_shared().device.queue.read_buffer(renderer._splat_step._accumulation)
        n_slots = self.gfx.node.n_slots
        # The buffer may be larger: it is kept when fewer slots are drawn.
        words = np.frombuffer(raw, np.uint32)[: width * height * n_slots * 2]
        words = words.astype(float).reshape(height, width, n_slots, 2)
        values = (words[..., 0] + 2.0**32 * words[..., 1]) / FIXED_SCALE
        return np.moveaxis(values, -1, 0)


def bind(store, scene, matrix: np.ndarray) -> AffineTransform:
    """A homogeneous matrix as the store's data-to-world."""
    return AffineTransform.from_matrix(
        matrix,
        store.data_coordinate_systems[0],
        scene.dims.world_coordinate_system,
        name="data_to_world",
    )


def clipping_plane(store, normal, offset) -> ClippingPlane:
    """A plane in the store's data coordinates."""
    system = store.data_coordinate_systems[0]
    return ClippingPlane(
        plane=Plane(coordinate_system=system.id, normal=np.array(normal), offset=offset)
    )


def scene(name: str, **kwargs) -> GaussianSplatScene:
    """The scene of one of `CASES`."""
    case = dict(CASES[name])
    appearance = {"force_level": case.pop("level") + 1}
    if "extra_sigma" in case:
        appearance["extra_sigma"] = case.pop("extra_sigma")
    return GaussianSplatScene(
        case.pop("displayed"), appearance=appearance, **case, **kwargs
    )
