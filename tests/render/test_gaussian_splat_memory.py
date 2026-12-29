"""The in-memory Gaussian splat visual: frames written by the caller, drawn as light."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.controller import CellierController
from cellier.convenience.capture import _fit_cameras, _wait_until_loaded
from cellier.data import SPLAT_INSTANCE_DTYPE, GaussianSplatMemoryStore
from cellier.render._config import RenderManagerConfig
from cellier.render._splats import FIXED_SCALE, INSTANCE_DTYPE, SplatNode
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    GaussianSplatVisual,
    InMemoryGaussianSplatAppearance,
    VisualOutline,
)

pytestmark = pytest.mark.usefixtures("offscreen_renderer")

WORLD = [("z", "space"), ("y", "space"), ("x", "space")]
BOUNDS = ((0.0, 20.0), (0.0, 20.0), (0.0, 20.0))
CENTER = np.array([[10.0, 10.0, 10.0]])


def _channel(color: str = "#ff0000") -> GaussianSplatChannelAppearance:
    return GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.01), color=color)


class GaussianSplatMemoryScene:
    """One in-memory Gaussian splat visual on one offscreen canvas."""

    def __init__(
        self,
        displayed=("z", "y", "x"),
        channels=None,
        *,
        data_axes=("z", "y", "x"),
        **appearance,
    ):
        self.store = GaussianSplatMemoryStore(bounds=BOUNDS[-len(data_axes) :])
        self.controller = CellierController(gui="offscreen")
        scene = self.controller.add_scene(
            coordinate_system=WORLD[-len(data_axes) :],
            displayed_axes=displayed,
            name="scene",
        )
        self.scene_id = scene.id
        self.visual = self.controller.add_gaussian_splat(
            self.store,
            scene.id,
            channels or {0: _channel()},
            appearance=InMemoryGaussianSplatAppearance(**appearance),
        )
        self.controller.add_canvas(scene_id=scene.id, canvas_size=(48, 40))
        self.canvas_id = self.controller.get_canvas_ids(scene.id)[0]
        self.view = self.controller.get_canvas_view(self.canvas_id)
        self.view._renderer.pixel_scale = 1

        async def go():
            _fit_cameras(self.controller)
            self.controller.reslice_all()
            await _wait_until_loaded(self.controller)

        asyncio.run(go())

    @property
    def gfx(self):
        scene = self.controller._render_manager._scenes[self.scene_id]
        return scene.get_visual(self.visual.id)

    def light(self) -> np.ndarray:
        """``(slot, y, x)`` weight per pixel after a draw."""
        self.view.widget.draw()
        renderer = self.view._renderer
        width, height = renderer._blender.size
        n_slots = self.gfx.node.n_slots
        if renderer._splat_step is None or not self.gfx.node.runs:
            # Nothing to draw: the splat pass did not run.
            return np.zeros((n_slots, height, width))
        raw = get_shared().device.queue.read_buffer(renderer._splat_step._accumulation)
        words = np.frombuffer(raw, np.uint32)[: width * height * n_slots * 2]
        words = words.astype(float).reshape(height, width, n_slots, 2)
        values = (words[..., 0] + 2.0**32 * words[..., 1]) / FIXED_SCALE
        return np.moveaxis(values, -1, 0)


@pytest.mark.parametrize("n_axes", [2, 3])
@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_extra_sigma_needs_a_number_per_axis(n_axes, n):
    extra = tuple(float(k + 1) for k in range(n))
    axes = ("z", "y", "x")[-n_axes:]
    if n == n_axes:
        scene = GaussianSplatMemoryScene(axes, data_axes=axes, extra_sigma=extra)
        assert scene.gfx.node.extra_variance[:n] == tuple(v * v for v in extra)
        return
    with pytest.raises(ValueError, match=f"{n_axes} axes"):
        GaussianSplatMemoryScene(axes, data_axes=axes, extra_sigma=extra)
    good = (2.0,) * n_axes
    scene = GaussianSplatMemoryScene(axes, data_axes=axes, extra_sigma=good)
    appearance, node = scene.visual.appearance, scene.gfx.node
    before = node.extra_variance
    with pytest.raises(Exception, match=f"{n_axes} axes"):
        appearance.extra_sigma = extra
    assert appearance.extra_sigma == good
    assert node.extra_variance == before
    appearance.cutoff = 2.5
    assert node.cutoff == 2.5


def test_the_store_layout_is_the_shaders_layout():
    assert SPLAT_INSTANCE_DTYPE == INSTANCE_DTYPE


def test_write_packs_columns():
    store = GaussianSplatMemoryStore(bounds=BOUNDS)
    covariance = np.array([[[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]]])
    store.write(CENTER, weights=[2.0], covariance=covariance, channel=[5])
    instance = store.instances[0]
    np.testing.assert_allclose(instance["position"], [10, 10, 10], rtol=0, atol=0)
    np.testing.assert_allclose(
        instance["cov_a"], [1.0, 0.1, 0.2, 2.0], rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(instance["cov_b"], [0.3, 3.0], rtol=1e-6, atol=0)
    assert instance["weight"] == 2.0
    assert instance["channel"] == 5


def test_a_2d_store_writes_sigma_on_two_axes():
    store = GaussianSplatMemoryStore(bounds=BOUNDS[:2])
    store.write(np.array([[1.0, 2.0]]), sigma=0.5)
    instance = store.instances[0]
    np.testing.assert_allclose(instance["position"], [1, 2, 0], rtol=0, atol=0)
    np.testing.assert_allclose(instance["cov_a"], [0.25, 0, 0, 0.25], rtol=0, atol=0)
    np.testing.assert_allclose(instance["cov_b"], [0, 0], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("colors", "expected"),
    [
        (None, [[255] * 4] * 2),
        (np.array([1, 2, 3], "u1"), [[1, 2, 3, 255]] * 2),
        (np.array([1, 2, 3, 0], "u1"), [[1, 2, 3, 0]] * 2),
        (np.array([[1, 2, 3], [4, 5, 6]], "u1"), [[1, 2, 3, 255], [4, 5, 6, 255]]),
        (np.array([[1, 2, 3, 4], [5, 6, 7, 8]], "u1"), [[1, 2, 3, 4], [5, 6, 7, 8]]),
        ((1.0, 0.5, 0.0), [[255, 128, 0, 255]] * 2),
        (np.array([[0, 0.2, 1, 0.4]] * 2, "f4"), [[0, 51, 255, 102]] * 2),
        (np.array([0, 0.2, 1, 0.4], "f2"), [[0, 51, 255, 102]] * 2),
    ],
)
def test_colors_are_packed(colors, expected):
    store = GaussianSplatMemoryStore(bounds=BOUNDS)
    store.write(np.repeat(CENTER, 2, axis=0), colors=colors)
    assert store.instances["color"].tolist() == expected


@pytest.mark.parametrize(
    ("colors", "error", "message"),
    [
        (np.zeros((3, 4), "u1"), ValueError, "one per splat"),
        (np.zeros((2, 2), "u1"), ValueError, "one per splat"),
        (np.uint8(3), ValueError, "one per splat"),
        ([255, 0, 0], TypeError, "uint8, or floats"),
        ((True, False, False), TypeError, "uint8, or floats"),
        (["red", "green", "blue"], TypeError, "uint8, or floats"),
        ((0.0, 1.5, 0.0), ValueError, "from 0 to 1"),
        ((0.0, -0.1, 0.0), ValueError, "from 0 to 1"),
        ((0.0, np.nan, 0.0), ValueError, "from 0 to 1"),
        ((0.0, np.inf, 0.0), ValueError, "from 0 to 1"),
    ],
)
def test_bad_colors_are_refused_and_the_frame_is_kept(colors, error, message):
    store = GaussianSplatMemoryStore(bounds=BOUNDS)
    store.write(CENTER)
    with pytest.raises(error, match=message):
        store.write(np.repeat(CENTER, 2, axis=0), colors=colors)
    assert store.n_splats == 1
    assert store.frame == 1


def test_colors_reach_the_gpu_and_change_nothing_drawn(monkeypatch):
    scene = GaussianSplatMemoryScene()
    uploaded = []
    write = SplatNode.write_instances

    def record(self, instances, *args, **kwargs):
        uploaded.append(instances["color"].copy())
        write(self, instances, *args, **kwargs)

    monkeypatch.setattr(SplatNode, "write_instances", record)
    rng = np.random.default_rng(0)
    positions = rng.uniform(5, 15, (50, 3))
    scene.store.write(positions)
    white = scene.light()
    colors = rng.integers(0, 256, (50, 4), np.uint8)
    scene.store.write(positions, colors=colors)
    np.testing.assert_array_equal(scene.light(), white)
    assert (uploaded[0] == 255).all()
    np.testing.assert_array_equal(uploaded[-1], colors)


def test_bad_writes_are_refused():
    store = GaussianSplatMemoryStore(bounds=BOUNDS)
    with pytest.raises(ValueError, match="positions"):
        store.write(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="not both"):
        store.write(np.zeros((1, 3)), sigma=1.0, covariance=np.eye(3)[None])
    with pytest.raises(TypeError):
        store.write_instances(np.zeros(4, np.float32))
    with pytest.raises(ValueError):
        GaussianSplatMemoryStore(bounds=((0, 1),))
    with pytest.raises(ValueError):
        GaussianSplatMemoryStore(bounds=((1, 0), (0, 1)))


def test_each_write_is_a_contents_change_and_counts_a_frame():
    store = GaussianSplatMemoryStore(bounds=BOUNDS)
    changes = []
    store.data_changed.connect(changes.append)
    store.write(CENTER)
    store.write(CENTER)
    assert [change.kind for change in changes] == ["contents", "contents"]
    assert store.frame == 2


def test_the_store_saves_its_bounds_and_not_its_splats():
    store = GaussianSplatMemoryStore(bounds=BOUNDS)
    store.write(np.ones((10, 3)))
    loaded = GaussianSplatMemoryStore.model_validate_json(store.model_dump_json())
    assert loaded.bounds == BOUNDS
    assert loaded.n_splats == 0


def test_the_visual_model_round_trips():
    visual = GaussianSplatVisual(
        name="v",
        data_store_id="x",
        channels={3: _channel()},
        appearance=InMemoryGaussianSplatAppearance(cutoff=2.5),
    )
    loaded = GaussianSplatVisual.model_validate_json(visual.model_dump_json())
    assert loaded.appearance.cutoff == 2.5
    assert set(loaded.channels) == {3}


def test_the_visual_refuses_an_outline_and_a_channel_past_63():
    with pytest.raises(ValueError, match="outlined"):
        GaussianSplatVisual(
            name="v",
            data_store_id="x",
            channels={0: _channel()},
            outline=VisualOutline(slot=1),
        )
    with pytest.raises(ValueError, match="0 to 63"):
        GaussianSplatVisual(name="v", data_store_id="x", channels={64: _channel()})


def test_a_written_frame_is_drawn_without_a_reslice():
    scene = GaussianSplatMemoryScene()
    assert scene.light().sum() == pytest.approx(0.0, abs=1e-9)
    scene.store.write(CENTER, weights=[3.0], sigma=1.0)
    assert scene.gfx.uploaded_frame == scene.store.frame
    assert scene.light().sum() == pytest.approx(3.0, rel=0.02)


def test_a_write_asks_for_a_draw(monkeypatch):
    scene = GaussianSplatMemoryScene()
    asked = []
    monkeypatch.setattr(
        scene.controller, "_request_draw_for_scene", lambda scene_id: asked.append(1)
    )
    scene.store.write(CENTER)
    assert asked


def test_splats_without_weight_or_channel_are_not_drawn():
    scene = GaussianSplatMemoryScene()
    positions = np.repeat(CENTER, 4, axis=0)
    scene.store.write(
        positions, weights=[1.0, 0.0, -2.0, 1.0], sigma=1.0, channel=[0, 0, 0, 7]
    )
    assert scene.light().sum() == pytest.approx(1.0, rel=0.02)


def test_the_buffer_is_kept_while_the_frame_fits():
    scene = GaussianSplatMemoryScene()
    scene.store.write(np.repeat(CENTER, 100, axis=0), sigma=1.0)
    buffer = scene.gfx.node._instances
    scene.store.write(np.repeat(CENTER, 60, axis=0), sigma=1.0)
    assert scene.gfx.node._instances is buffer
    assert scene.gfx.node.runs == ((0, 60),)
    scene.store.write(np.repeat(CENTER, 1000, axis=0), sigma=1.0)
    assert scene.gfx.node._instances is not buffer
    assert scene.gfx.node._instances.size >= 1000 * INSTANCE_DTYPE.itemsize


def test_an_empty_frame_draws_nothing():
    scene = GaussianSplatMemoryScene()
    scene.store.write(CENTER, sigma=1.0)
    scene.store.write(np.zeros((0, 3)))
    assert scene.light().sum() == pytest.approx(0.0, abs=1e-9)


def test_two_channels_are_added_up_apart():
    scene = GaussianSplatMemoryScene(channels={0: _channel(), 2: _channel("#00ff00")})
    scene.store.write(
        np.repeat(CENTER, 2, axis=0), weights=[1.0, 2.0], sigma=1.0, channel=[0, 2]
    )
    per_slot = scene.light().sum(axis=(1, 2))
    # Only visible channels take a slot, in channel order.
    np.testing.assert_allclose(per_slot, [1.0, 2.0], rtol=0.02, atol=1e-6)


def test_a_hidden_channel_adds_no_light():
    scene = GaussianSplatMemoryScene()
    scene.store.write(CENTER, sigma=1.0)
    scene.visual.channels[0].visible = False
    assert scene.light().sum() == pytest.approx(0.0, abs=1e-9)


def test_a_2d_view_adds_up_every_depth():
    scene = GaussianSplatMemoryScene(displayed=("y", "x"))
    positions = np.array([[2.0, 10.0, 10.0], [18.0, 10.0, 10.0]])
    scene.store.write(positions, weights=[1.0, 1.0], sigma=1.0)
    assert scene.light().sum() == pytest.approx(2.0, rel=0.02)


def test_appearance_changes_reach_the_node():
    scene = GaussianSplatMemoryScene()
    scene.visual.appearance.cutoff = 2.5
    scene.visual.appearance.camera_motion = "full"
    assert scene.gfx.node.cutoff == 2.5
    assert scene.gfx.node.half_resolution_while_moving is False


def test_the_node_bounds_are_the_store_bounds():
    scene = GaussianSplatMemoryScene()
    scene.store.write(CENTER, sigma=1.0)
    np.testing.assert_allclose(
        np.sort(scene.gfx.node.bounds, axis=0), [[0, 0, 0], [20, 20, 20]], atol=1e-6
    )


def test_max_fps_is_configured_and_set_live():
    assert RenderManagerConfig().max_fps == 30.0
    controller = CellierController(gui="offscreen")
    controller.set_max_fps(60)
    assert controller.render_config.max_fps == 60.0
    with pytest.raises(ValueError):
        controller.set_max_fps(0)
