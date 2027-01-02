"""One small visual of each kind on an offscreen canvas that draws on demand.

`Shown.change` makes a change, loads and draws what it asked for, and reports
whether it asked at all and whether the picture left on the canvas is stale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple
from uuid import UUID

import numpy as np

from cellier.controller import CellierController
from cellier.data import (
    SPLAT_INSTANCE_DTYPE,
    ColorColumns,
    GaussianSplatMemoryStore,
    GraphMemoryStore,
    ImageMemoryStore,
    LabelMemoryStore,
    LinesMemoryStore,
    MeshMemoryStore,
    PointsMemoryStore,
)
from cellier.data.mesh import MeshLevel, MultiscaleMeshStore
from cellier.render._config import (
    AmbientOcclusionConfig,
    OutlineConfig,
    RenderManagerConfig,
    TemporalAccumulationConfig,
)
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    InMemoryImageChannelAppearance,
    InMemoryImageRenderConfig,
    InMemoryLabelRenderConfig,
    MeshFlatAppearance,
    MeshPhongAppearance,
    MultiscaleGaussianSplatRenderConfig,
    MultiscaleImageChannelAppearance,
    MultiscaleImageRenderConfig,
    MultiscaleLabelRenderConfig,
    TrailConfig,
    VisualOutline,
)
from tests._meshes import uv_sphere
from tests.render import _gaussian_splat_scene, _masked
from tests.render.conftest import drain_loading

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

WORLD = [("t", "time"), ("z", "space"), ("y", "space"), ("x", "space")]
ALL_3D = ("z", "y", "x")
ALL_2D = ("y", "x")
SHAPE = (2, 16, 16, 16)
BUDGET = 16 * 1024**2


class Outcome(NamedTuple):
    """What came of one change."""

    asked: bool  # some canvas was asked for a frame
    stale: bool  # a forced frame differs from the last one that was asked for


class Shown:
    """One visual of *kind*, loaded, fitted and drawn."""

    def __init__(self, kind: str, root: Path, displayed=ALL_3D) -> None:
        # No accumulation: one frame shows a change in full.  Outlines and
        # occlusion are on, since some fields act only through them.
        self.controller = CellierController(
            gui="offscreen",
            render_config=RenderManagerConfig(
                update_mode="ondemand",
                temporal=TemporalAccumulationConfig(enabled=False),
                outline=OutlineConfig(enabled=True),
                ambient_occlusion=AmbientOcclusionConfig(enabled=True),
            ),
        )
        self.root = root
        self.scene = self.controller.add_scene(
            # An in-memory splat store has at most three axes.
            coordinate_system=WORLD[1:] if kind == "splats" else WORLD,
            displayed_axes=displayed,
            name="scene",
            render_modes={"2d", "3d"},
            lighting="default",
        )
        self.visual = KINDS[kind](self)
        self.store = self.controller.get_data_store(UUID(self.visual.data_store_id))
        self.controller.add_canvas(self.scene.id, canvas_size=(64, 48))
        self.canvas_id = self.controller.get_canvas_ids(self.scene.id)[0]
        self.view = self.controller.get_canvas_view(self.canvas_id)
        self._asked = False
        ask = self.view.widget.request_draw

        def request_draw(draw_function=None) -> None:
            self._asked = True
            ask(draw_function)

        self.view.widget.request_draw = request_draw

    async def load(self) -> None:
        """Fit, load and draw until nothing asks for a frame."""
        self.controller.fit_camera(self.scene.id)
        self.controller.reslice_all()
        await self._draw_what_is_asked()

    async def _draw_what_is_asked(self) -> bool:
        asked = False
        for _ in range(100):
            await drain_loading(self.controller)
            if not self._asked:
                return asked
            asked, self._asked = True, False
            self.picture = self._draw()
        raise AssertionError("the canvas never came to rest")

    def _draw(self) -> np.ndarray:
        # Ray starts and occlusion samples vary from frame to frame, which
        # accumulation averages out.  Draw every frame alike, to compare them.
        self.controller.render_manager.reset_frame_counters(self.scene.id)
        return np.asarray(self.view.widget.draw()).copy()

    async def change(self, make: Callable[[], object]) -> Outcome:
        """Make a change and say what came of it; the canvas is at rest after."""
        self._asked = False
        make()
        asked = await self._draw_what_is_asked()
        self.view.invalidate_accumulation()
        fresh = self._draw()
        stale = not np.array_equal(fresh, self.picture)
        self.picture, self._asked = fresh, False
        return Outcome(asked, stale)


# -- the kinds ---------------------------------------------------------------------


def _volume() -> np.ndarray:
    """Blocks of different brightness, so that no two tiles look alike."""
    data = np.random.default_rng(0).random(SHAPE).astype(np.float32) * 0.2
    data[:, 3:13, 3:13, 3:13] += 0.5
    data[:, 3:13, 3:8, 3:13] += 0.2
    return data


def _labels() -> np.ndarray:
    data = np.zeros(SHAPE, np.int32)
    data[:, 3:13, 3:8, 3:13] = 3
    data[:, 3:13, 8:13, 3:13] = 7
    return data


def _xyz(n: int, seed: int = 0) -> np.ndarray:
    """*n* points ``(t, z, y, x)`` at ``t = 0``."""
    zyx = np.random.default_rng(seed).random((n, 3)) * 12 + 2
    return np.concatenate([np.zeros((n, 1)), zyx], axis=1).astype(np.float32)


def _rgba(n: int, seed: int = 1) -> np.ndarray:
    """*n* opaque colours."""
    rgba = np.random.default_rng(seed).random((n, 4)).astype(np.float32)
    rgba[:, 3] = 1.0
    return rgba


def _sphere(n_lat: int = 8) -> tuple[np.ndarray, np.ndarray]:
    zyx, faces = uv_sphere(radius=6.0, centre=(8.0, 8.0, 8.0), n_lat=n_lat, n_lon=16)
    return np.concatenate([np.zeros((len(zyx), 1)), zyx], axis=1).astype("f4"), faces


def _outline() -> VisualOutline:
    """A new outline: a visual keeps the one it is given, so none is shared."""
    return VisualOutline(slot=1)


def _image(s: Shown):
    return s.controller.add_image(
        ImageMemoryStore(data=_volume()),
        s.scene.id,
        channel_axis=0,
        channels={0: InMemoryImageChannelAppearance(color_map="red", clim=(0.0, 1.0))},
        render_config=InMemoryImageRenderConfig(gpu_budget_bytes=BUDGET, block_size=8),
        outline=_outline(),
    )


def _multiscale_image(s: Shown):
    return s.controller.add_image_multiscale(
        _masked.lazy_store(s.root, "image", _volume()),
        s.scene.id,
        channel_axis=0,
        channels={
            0: MultiscaleImageChannelAppearance(color_map="red", clim=(0.0, 1.0))
        },
        render_config=MultiscaleImageRenderConfig(
            gpu_budget_bytes=BUDGET, gpu_budget_bytes_2d=BUDGET, block_size=8
        ),
        outline=_outline(),
    )


def _masked_image(s: Shown):
    return s.controller.add_masked_image(
        _masked.lazy_store(s.root, "mask", _volume()),
        _masked.lazy_store(s.root, "value", _volume()[..., ::-1].copy()),
        s.scene.id,
        render_config=_masked.masked_config(block_size=8),
        outline=_outline(),
    )


def _label_memory(s: Shown):
    return s.controller.add_labels(
        LabelMemoryStore(data=_labels()),
        s.scene.id,
        render_config=InMemoryLabelRenderConfig(gpu_budget_bytes=BUDGET, block_size=8),
        outline=_outline(),
    )


def _multiscale_labels(s: Shown):
    return s.controller.add_labels_multiscale(
        _masked.lazy_store(s.root, "labels", _labels()),
        s.scene.id,
        render_config=MultiscaleLabelRenderConfig(
            gpu_budget_bytes=BUDGET, gpu_budget_bytes_2d=BUDGET, block_size=8
        ),
        outline=_outline(),
    )


def _mesh(appearance):
    def add(s: Shown):
        positions, indices = _sphere()
        return s.controller.add_mesh(
            MeshMemoryStore(
                positions=positions,
                indices=indices,
                colors=_rgba(len(positions)),
                colors_layout="vertex",
            ),
            s.scene.id,
            appearance(),
            outline=_outline(),
        )

    return add


def _multiscale_mesh(s: Shown):
    levels = [
        MeshLevel(positions=p, indices=i, colors=_rgba(len(p)), colors_layout="vertex")
        for p, i in (_sphere(12), _sphere(4))
    ]
    return s.controller.add_multiscale_mesh(
        MultiscaleMeshStore(levels=levels),
        s.scene.id,
        MeshFlatAppearance(),
        outline=_outline(),
    )


def _points(s: Shown):
    return s.controller.add_points(
        PointsMemoryStore(
            positions=_xyz(30), colors=_rgba(30), sizes=np.linspace(4, 12, 30)
        ),
        s.scene.id,
        outline=_outline(),
    )


def _lines(s: Shown):
    return s.controller.add_lines(
        LinesMemoryStore(positions=_xyz(30), colors=_rgba(30)),
        s.scene.id,
        outline=_outline(),
    )


def _graph(s: Shown):
    return s.controller.add_graph(
        GraphMemoryStore(
            positions=_xyz(12),
            edges=np.stack([np.arange(11), np.arange(1, 12)], axis=1),
            node_colors=_rgba(12),
            node_sizes=np.linspace(4, 12, 12),
            edge_colors=_rgba(11),
        ),
        s.scene.id,
        trail={0: TrailConfig(before=1.0, after=1.0, fade=True)},
        outline=_outline(),
    )


def splat_rows(n: int = 20, seed: int = 0) -> np.ndarray:
    """Instances for a `GaussianSplatMemoryStore`."""
    rows = np.zeros(n, SPLAT_INSTANCE_DTYPE)
    rows["position"] = np.random.default_rng(seed).random((n, 3)) * 12 + 2
    rows["weight"] = 1.0
    rows["cov_a"] = rows["cov_b"] = 1.0
    return rows


def _splats(s: Shown):
    store = GaussianSplatMemoryStore(bounds=((0.0, 16.0),) * 3)
    store.write_instances(splat_rows())
    return s.controller.add_gaussian_splat(store, s.scene.id, {0: _light()})


def _light(color: str = "#ff0000") -> GaussianSplatChannelAppearance:
    return GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.01), color=color)


def _multiscale_splats(s: Shown):
    rows = _gaussian_splat_scene.table()
    return s.controller.add_gaussian_splat_multiscale(
        _gaussian_splat_scene.store(
            {**rows, **dict(zip("rgb", _rgba(len(rows["t"])).T, strict=False))},
            color=ColorColumns(red="r", green="g", blue="b"),
        ),
        s.scene.id,
        {0: _light(), 1: _light("#00ff00")},
        render_config=MultiscaleGaussianSplatRenderConfig(gpu_budget_bytes=BUDGET),
    )


KINDS: dict[str, Callable] = {
    "image": _image,
    "multiscale_image": _multiscale_image,
    "masked_image": _masked_image,
    "labels": _label_memory,
    "multiscale_labels": _multiscale_labels,
    "mesh_flat": _mesh(MeshFlatAppearance),
    "mesh_phong": _mesh(MeshPhongAppearance),
    "multiscale_mesh": _multiscale_mesh,
    "points": _points,
    "lines": _lines,
    "graph": _graph,
    "splats": _splats,
    "multiscale_splats": _multiscale_splats,
}
