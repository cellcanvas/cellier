"""Splats that cover what is behind them: ``transparency_mode="weighted_blend"``."""

from __future__ import annotations

import math

import numpy as np
import pygfx as gfx
import pytest
from pydantic import ValidationError

from cellier.render import _splats
from cellier.render._splats import SplatChannel, SplatNode
from cellier.render.visuals._gaussian_splat import raise_flat_data
from cellier.visuals import (
    InMemoryGaussianSplatAppearance,
    MultiscaleGaussianSplatAppearance,
)
from tests.render import _gaussian_splat_scene as scenes
from tests.render.test_gaussian_splat_memory import GaussianSplatMemoryScene
from tests.render.test_splat_color import (
    COLOR,
    FULL,
    MIDDLE,
    WHITE,
    YX,
    _channel,
    _colored,
    _image,
    _linear,
    _srgb,
    way,  # noqa: F401
)
from tests.render.test_splats import (
    SIZE,
    _camera,
    _close,
    _Frame,
    _instances,
    _quad,
)

pytestmark = pytest.mark.usefixtures("offscreen_renderer")

RED, BLUE = (255, 0, 0), (0, 0, 255)
ZYX = ("z", "y", "x")
#: Light of a splat with weight 1 and sigma 8 at its centre.
PEAK = 1 / (2 * math.pi * 8.0**2)


def _node(instances, limits=FULL, n_channels=1, **kwargs) -> SplatNode:
    node = SplatNode(
        [SplatChannel(WHITE, limits)] * n_channels,
        **({"color_mode": "vertex", "transparency_mode": "weighted_blend"} | kwargs),
    )
    node.set_instances(instances)
    return node


def _pair(n_channels=1, first=RED, second=BLUE, sigma=8.0) -> np.ndarray:
    """Two equal splats behind one another; the first is on the side of +z."""
    pair = _colored([(0, 0, 30), (0, 0, -30)], (*first, 255), sigma=sigma)
    pair["color"][1] = (*second, 255)
    pair["channel"] = [0, n_channels - 1]
    return pair


def _mean(near, far, beta) -> np.ndarray:
    """The colour of two equal splats, one at each end of the depths."""
    share = 1 / (1 + math.exp(-beta))
    return _srgb(share * _linear(near) + (1 - share) * _linear(far))


def _cloud(n=300, n_channels=2) -> np.ndarray:
    rng = np.random.default_rng(4)
    out = _colored(rng.uniform(-45, 45, (n, 3)), (0, 0, 0, 0), sigma=5.0)
    out["color"] = rng.integers(0, 256, (n, 4))
    out["channel"] = rng.integers(0, n_channels, n)
    return out


# ---------------------------------------------------------------------------
# The picture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("beta", [0.0, 1.0, 4.0, 8.0])
@pytest.mark.parametrize("n_channels", [1, 2])
def test_near_splats_weigh_more_from_both_sides(way, n_channels, beta):  # noqa: F811
    node = _node(_pair(n_channels), n_channels=n_channels, depth_weight=beta)
    assert bool(node.n_color_layers) is (way == "blend")
    camera = _camera()
    for angle, near, far in ((0.0, RED, BLUE), (math.pi, BLUE, RED)):
        camera.local.euler_y = angle
        pixel = _Frame(node, camera=camera).draw()[MIDDLE]
        assert _close(pixel, _mean(near, far, beta), 1)


def test_colours_of_channels_are_weighted_too(way):  # noqa: F811
    node = _node(_pair(2), n_channels=2, color_mode="uniform", depth_weight=1.0)
    node.channels = tuple(SplatChannel(tuple(_linear(c)), FULL) for c in (RED, BLUE))
    assert _close(_Frame(node).draw()[MIDDLE], _mean(RED, BLUE, 1.0), 1)


@pytest.mark.parametrize("distance", [100.0, 200.0])
def test_zoom_keeps_the_mix_under_perspective(way, distance):  # noqa: F811
    camera = gfx.PerspectiveCamera(50, SIZE[0] / SIZE[1], depth_range=(1, 1000))
    camera.local.position = (0, 0, distance)
    camera.look_at((0, 0, 0))
    node = _node(_pair(sigma=12.0), depth_weight=1.0, floor_px=0.01)
    pixel = _Frame(node, camera=camera).draw()[MIDDLE]
    assert _close(pixel, _mean(RED, BLUE, 1.0), 2)


@pytest.mark.parametrize("opacity", [1.0, 0.5])
def test_the_upper_limit_covers_63_percent(way, opacity):  # noqa: F811
    behind = _quad(400, 400, 0, -50, "#0000ff")
    node = _node(_colored((0, 0, 0), (*RED, 255), sigma=8.0), depth_weight=4.0)
    node.channels = (SplatChannel(WHITE, (0.0, PEAK), opacity),)
    image = _Frame(behind, node).draw()
    cover = 1 - math.exp(-opacity)
    expected = _srgb(cover * _linear(RED) + (1 - cover) * _linear(BLUE))
    assert _close(image[MIDDLE], expected, 3)
    assert _close(image[2, 2], BLUE, 0)


def test_an_object_in_front_hides_the_splats(way):  # noqa: F811
    front = _quad(400, 400, 0, 50, "#00ff00")
    assert _close(_Frame(front, _node(_pair())).draw()[MIDDLE], (0, 255, 0), 0)


def test_draw_order_changes_nothing(way):  # noqa: F811
    cloud = _cloud()
    order = np.random.default_rng(1).permutation(len(cloud))
    limits = (0.0, 0.02)
    first, second = (_Frame(_node(c, limits, 2)).draw() for c in (cloud, cloud[order]))
    assert first.std() > 5
    # Blended sums are rounded, in the order drawn.
    assert np.abs(first - second).max() <= (way == "blend")


@pytest.mark.parametrize("color_mode", ["uniform", "vertex"])
def test_both_ways_draw_the_same_picture(monkeypatch, color_mode):
    if not _splats._float_blend.blend_layers():
        pytest.skip("this GPU does not blend 32-bit floats")
    images = []
    for blending in (True, False):
        monkeypatch.setattr(_splats, "FLOAT_BLENDING", blending)
        node = _node(_cloud(), (0.0, 0.02), 2, color_mode=color_mode)
        assert bool(node.n_color_layers) is blending
        images.append(_Frame(node).draw())
    assert images[0].std() > 5
    assert np.abs(images[0] - images[1]).max() <= 1


def test_half_resolution_keeps_the_picture(way):  # noqa: F811
    cloud = _cloud()
    cloud["cov_a"][:, [0, 3]] = 100
    node = _node(cloud, (0.0, 0.02), 2, half_resolution_while_moving=True)
    frame = _Frame(node)
    still = frame.draw()
    frame.renderer.camera_moving = True
    moving = frame.draw()
    inner = (slice(6, -6), slice(6, -6))
    assert 0 < np.abs(still[inner] - moving[inner]).max() <= 12


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


def test_a_faint_far_splat_keeps_its_colour(way):  # noqa: F811
    both = np.concatenate(
        [
            _colored((0, 0, 40), (*RED, 255), sigma=0.1, weight=1e-9),
            _colored((0, 0, -40), (*BLUE, 255), sigma=60.0, weight=1.0),
        ]
    )
    image = _Frame(_node(both, (0.0, 1e-6), depth_weight=8.0)).draw()
    assert _close(image[MIDDLE[0], MIDDLE[1] + 30], BLUE, 3)


@pytest.mark.parametrize("limits", [(10.0, 20.0), (-1.0, 1.0)])
def test_empty_pixels_show_the_background(way, limits):  # noqa: F811
    node = _node(_pair(sigma=2.0), limits)
    image = _Frame(_quad(400, 400, 0, -50, "#336699"), node).draw()
    assert _close(image[5, 5], (0x33, 0x66, 0x99), 0)
    lit = np.abs(image[MIDDLE] - (0x33, 0x66, 0x99)).max() > 20
    assert lit == (limits[0] < 0)


def test_splats_outside_the_bounds_are_drawn(way):  # noqa: F811
    node = _node(_colored([(-30, 0, 45), (30, 0, -45)], (*RED, 255)), depth_weight=8.0)
    node.bounds = np.array([[-40.0, -5, -5], [40, 5, 5]])
    image = _Frame(node).draw()
    for x in (-30, 30):
        assert _close(image[MIDDLE[0], MIDDLE[1] + x], RED, 1)


def test_the_largest_pixel_mass_fits_the_atomic_sums(monkeypatch):
    monkeypatch.setattr(_splats, "FLOAT_BLENDING", False)
    heavy = _instances([(0, 0, 30), (0, 0, -30)], sigma=1e-3, weight=[6e8, 1e-9])
    frame = _Frame(_node(heavy, depth_weight=8.0, color_mode="uniform"))
    frame.draw()
    mass, weighted = frame.accumulation(n_slots=2)
    at = np.unravel_index(mass.argmax(), mass.shape)
    assert 1e8 < mass[at] < 3.7e8
    assert weighted[at] / mass[at] == pytest.approx(math.exp(8), rel=1e-3)


def test_all_splats_at_one_depth(way):  # noqa: F811
    pair = _pair(first=RED, second=BLUE)
    pair["position"][:, 2] = 0
    assert _close(_Frame(_node(pair)).draw()[MIDDLE], _mean(RED, BLUE, 0.0), 1)


def test_moving_the_camera_keeps_the_range_of_depths():
    node = _node(_cloud())
    ranges = {}
    for perspective in (True, False):
        found = []
        for place in ((0, 0, 300), (90, 20, 300), (200, -50, 100), (0, 0, 40)):
            camera = (
                gfx.PerspectiveCamera(50, 1.2, depth_range=(1, 1000))
                if perspective
                else gfx.OrthographicCamera(120, 100, depth_range=(1, 1000))
            )
            camera.local.position = place
            camera.look_at((0, 0, 0))
            start, scale = _splats._weighted_depths(
                node, node.clip_from_data(camera), perspective=perspective
            )
            assert start >= 0
            found.append(scale)
        assert np.ptp(found) < 1e-6 * found[0]
        ranges[perspective] = found[0]
    diagonal = np.linalg.norm(np.diff(node.bounds, axis=0))
    assert ranges[True] == pytest.approx(1 / diagonal)
    assert ranges[False] == pytest.approx(999 / diagonal)


@pytest.mark.parametrize("tilt", [0.0, 0.01, 1.0])
def test_flat_data_in_a_3d_view_has_a_range_that_does_not_turn_with_the_camera(tilt):
    flat = np.eye(4)
    flat[:3, :3] = [[2, 0, 0], [0, 3, 0], [0, 0, 0]]
    points = np.array([(5.0, 6.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)])
    before = points @ flat.T
    raise_flat_data(flat)
    np.testing.assert_allclose(points @ flat.T, before)
    node = _node(_colored([(-20, -10, 0), (20, 10, 0)], (*RED, 255)))
    node.data_matrix = flat
    node.bounds = np.array([[-40.0, -30, 0], [40, 30, 0]])
    camera = _camera()
    camera.local.euler_y = tilt
    _, scale = _splats._weighted_depths(
        node, node.clip_from_data(camera), perspective=False
    )
    # 200 units of depth in the view, 100 on the diagonal.
    assert scale == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Sizes, picks and contrast
# ---------------------------------------------------------------------------


def test_the_sums_and_the_refusal_count_the_mode(monkeypatch):
    monkeypatch.setattr(_splats, "FLOAT_BLENDING", False)
    sums = {
        (color, mode): _splats.sums_per_slot(1, color, mode)
        for color in ("uniform", "vertex")
        for mode in ("add", "weighted_blend")
    }
    assert sums == {
        ("uniform", "add"): 1,
        ("uniform", "weighted_blend"): 2,
        ("vertex", "add"): 4,
        ("vertex", "weighted_blend"): 5,
    }
    limits = _splats.get_shared().device.limits
    limit = min(limits["max-storage-buffer-binding-size"], limits["max-buffer-size"])
    size = (1000, limit // (1000 * 5 * _splats.BYTES_PER_PIXEL_SUM) + 1)
    assert _splats.canvas_refusal(size, 1, "vertex", "add") is None
    assert _splats.canvas_refusal(size, 1, "vertex", "weighted_blend")


def test_picks_weigh_by_depth(way):  # noqa: F811
    pair = _pair()
    pair["weight"] = [1.0, 3.0]
    for mode, instance, share in (
        ("add", 1, 0.75),
        ("weighted_blend", 0, math.exp(4) / (math.exp(4) + 3)),
    ):
        frame = _Frame(_node(pair, transparency_mode=mode))
        frame.draw()
        hit = frame.renderer.pick_splats((MIDDLE[1], MIDDLE[0]), None)
        assert hit.instance == instance
        assert hit.mass_share == pytest.approx(share, rel=1e-3)


def test_densities_do_not_weigh_by_depth(way):  # noqa: F811
    found = []
    for mode in ("add", "weighted_blend"):
        node = _node(_cloud(), n_channels=2, transparency_mode=mode)
        frame = _Frame(node)
        frame.draw()
        renderer = frame.renderer
        found.append(
            renderer._splat_step.densities(
                node,
                node.clip_from_data(frame.camera),
                renderer._blender,
                reference=0.0,
                pixel_area=1.0,
            )
        )
    assert found[0].max() > 0
    np.testing.assert_array_equal(*found)


# ---------------------------------------------------------------------------
# The models and the two visuals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model", [InMemoryGaussianSplatAppearance, MultiscaleGaussianSplatAppearance]
)
def test_the_fields_refuse_other_values(model):
    appearance = model()
    assert (appearance.transparency_mode, appearance.depth_weight) == ("add", 4.0)
    for mode in ("blend", "multiply", "weighted_solid"):
        with pytest.raises(ValidationError):
            model(transparency_mode=mode)
    for weight in (-1.0, 8.5):
        with pytest.raises(ValidationError):
            model(depth_weight=weight)


def _memory_scene(displayed=ZYX, colors=(RED, BLUE), **appearance):
    scene = GaussianSplatMemoryScene(
        displayed, {0: _channel()}, color_mode="vertex", **appearance
    )
    scene.store.write(
        [(2.0, 10.0, 10.0), (18.0, 10.0, 10.0)],
        sigma=3.0,
        colors=np.array(colors, np.uint8),
    )
    return scene


def _multiscale_scene(displayed=ZYX, colors=(RED, BLUE), **appearance):
    source = scenes.table()
    rgb = np.where(source["z"][:, None] < 15, *np.array(colors, np.uint8)[:, None])
    source |= dict(zip("rgb", rgb.T, strict=True), a=np.full(len(rgb), 255, np.uint8))
    channels = {0: _channel(), 1: _channel()}
    return scenes.GaussianSplatScene(
        displayed,
        scenes.store(source, color=COLOR),
        channels=channels,
        appearance={"color_mode": "vertex", "force_level": 1, **appearance},
    )


KINDS = pytest.mark.parametrize(
    "make", [_memory_scene, _multiscale_scene], ids=["memory", "multiscale"]
)


def _redness(scene) -> float:
    """Red light over red and blue light."""
    total = _linear(_image(scene)).sum(axis=(0, 1))
    return float(total[0] / (total[0] + total[2]))


@KINDS
def test_the_near_end_gains_in_a_3d_view(way, make):  # noqa: F811
    camera = None
    for colors in ((RED, BLUE), (BLUE, RED)):
        plain = make(colors=colors)
        weighted = make(
            colors=colors, transparency_mode="weighted_blend", depth_weight=8.0
        )
        gain = _redness(weighted) - _redness(plain)
        # The first colour has the lower z; the data frame's first axis is z.
        weighted.view.widget.draw()
        matrix = weighted.view._renderer._splat_draws[0].clip_from_data
        assert matrix[3, 0] != 0
        red_is_near = (matrix[3, 0] > 0) == (colors[0] == RED)
        assert abs(gain) > 0.01
        assert (gain > 0) == red_is_near
        camera = matrix if camera is None else camera
        np.testing.assert_allclose(matrix, camera)


@KINDS
def test_a_2d_view_adds(way, make):  # noqa: F811
    images = [
        _image(make(YX, transparency_mode=mode)) for mode in ("add", "weighted_blend")
    ]
    assert images[0].max() > 100
    np.testing.assert_array_equal(*images)


@KINDS
def test_switching_redraws_and_loads_nothing(way, make, monkeypatch):  # noqa: F811
    scene = make()
    added = _image(scene)
    calls = []

    async def count(self, request):
        calls.append("read")

    # The in-memory store is not read: its splats are uploaded as written.
    monkeypatch.setattr(type(scene.store), "get_data", count, raising=False)
    monkeypatch.setattr(
        SplatNode, "write_instances", lambda self, *a, **k: calls.append("upload")
    )
    appearance = scene.visual.appearance
    appearance.transparency_mode = "weighted_blend"
    covered = _image(scene)
    assert np.abs(covered - added).max() > 20
    appearance.depth_weight = 0.0
    assert np.abs(_image(scene) - covered).max() > 5
    appearance.transparency_mode = "add"
    np.testing.assert_array_equal(_image(scene), added)
    assert calls == []


def test_changing_to_3d_starts_to_cover():
    scene = _memory_scene(YX, transparency_mode="weighted_blend")
    assert scene.gfx.node.transparency_mode == "add"
    scene.gfx.get_node_for_dims((0, 1, 2))
    assert scene.gfx.node.transparency_mode == "weighted_blend"
