"""Splats in their own colours: ``color_mode="vertex"``."""

from __future__ import annotations

import numpy as np
import pytest
import wgpu
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.data import (
    ColorColumns,
    estimate_contrast_limits,
)
from cellier.render import _float_blend, _splats
from cellier.render._splats import SplatChannel, SplatNode, SplatRegion
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    GaussianSplatHighlight,
    GaussianSplatSphere,
)
from tests.render import _gaussian_splat_scene as scenes
from tests.render._gaussian_splat_scene import GaussianSplatScene
from tests.render.test_gaussian_splat_memory import (
    CENTER,
    GaussianSplatMemoryScene,
)
from tests.render.test_splats import SIZE, _close, _Frame, _instances

pytestmark = pytest.mark.usefixtures("offscreen_renderer")

WHITE = (1.0, 1.0, 1.0)
#: Every pixel a splat lights is over the high limit: colour alone shows.
FULL = (0.0, 1e-9)
MIDDLE = (SIZE[1] // 2, SIZE[0] // 2)
YX = ("y", "x")


@pytest.fixture(params=["atomic", "blend"])
def way(request, monkeypatch) -> str:
    """Each way of adding colours up."""
    if request.param == "blend" and not _float_blend.blend_layers():
        pytest.skip("this GPU does not blend 32-bit floats")
    monkeypatch.setattr(_splats, "FLOAT_BLENDING", request.param == "blend")
    return request.param


def _colored(position, color, **kwargs) -> np.ndarray:
    instances = _instances(position, **kwargs)
    instances["color"] = color
    return instances


def _node(instances, limits=FULL, n_channels=1, **kwargs) -> SplatNode:
    node = SplatNode(
        [SplatChannel(WHITE, limits)] * n_channels,
        **({"color_mode": "vertex"} | kwargs),
    )
    node.set_instances(instances)
    return node


def _linear(srgb) -> np.ndarray:
    c = np.asarray(srgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(linear) -> np.ndarray:
    c = np.asarray(linear, float)
    out = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.round(255 * out)


def _cloud(n=400, n_channels=1) -> np.ndarray:
    rng = np.random.default_rng(3)
    position = np.column_stack(
        [rng.uniform(-60, 60, n), rng.uniform(-50, 50, n), np.zeros(n)]
    )
    out = _colored(position, rng.integers(0, 256, (n, 4)), sigma=5.0)
    out["channel"] = rng.integers(0, n_channels, n)
    return out


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("color", [(200, 100, 30), (255, 0, 0), (5, 5, 250)])
def test_a_splat_shows_its_colour(way, color):
    frame = _Frame(_node(_colored((0, 0, 0), (*color, 255))))
    assert _close(frame.draw()[MIDDLE], color, 1)


def test_splats_show_the_mean_of_their_colours_by_mass_and_alpha(way):
    red, blue = (255, 0, 0), (0, 0, 255)
    instances = np.concatenate(
        [
            _colored((0, 0, 0), (*red, 255), weight=1.0),
            _colored((0, 0, 0), (*blue, 51), weight=10.0),
        ]
    )
    frame = _Frame(_node(instances))
    # Masses 1 and 10 * 0.2.
    mean = (_linear(red) + 2 * _linear(blue)) / 3
    assert _close(frame.draw()[MIDDLE], _srgb(mean), 1)


def test_light_is_the_contrast_times_the_mean_colour(way):
    color = (255, 128, 0)
    limits = (0.0, 128 / 255 / (np.pi * 8.0**2))
    one = _colored((0, 0, 0), (*color, 128), sigma=8.0)
    weighted = _instances((0, 0, 0), sigma=8.0, weight=128 / 255)
    grey = _Frame(_node(weighted, limits, color_mode="uniform")).draw()[MIDDLE]
    assert 150 < grey[0] < 220
    expected = _srgb(_linear(grey) * _linear(color))
    assert _close(_Frame(_node(one, limits)).draw()[MIDDLE], expected, 2)


def test_a_transparent_splat_draws_nothing(way):
    frame = _Frame(_node(_colored((0, 0, 0), (255, 255, 255, 0))))
    assert frame.draw().max() == 0


def test_pixels_without_splats_stay_dark_under_a_negative_low_limit(way):
    node = _node(_colored((0, 0, 0), (255, 0, 0, 255), sigma=2.0), limits=(-1.0, 1.0))
    image = _Frame(node).draw()
    assert image[MIDDLE][0] > 100
    assert image[5, 5].max() == 0
    assert image[..., 1:].max() == 0


def test_one_colour_everywhere_is_the_uniform_picture(way):
    instances = _cloud()
    color = (30, 200, 90)
    instances["color"] = (*color, 255)
    limits = (0.0, 0.05)
    uniform = SplatNode([SplatChannel(tuple(_linear(color)), limits)])
    uniform.set_instances(instances)
    expected = _Frame(uniform).draw()
    assert expected.max() > 100
    image = _Frame(_node(instances, limits=limits)).draw()
    assert np.abs(image - expected).max() <= 1


@pytest.mark.parametrize("n_channels", [1, 3])
def test_both_ways_draw_the_same_picture(monkeypatch, n_channels):
    if not _float_blend.blend_layers():
        pytest.skip("this GPU does not blend 32-bit floats")
    images = []
    for blending in (True, False):
        monkeypatch.setattr(_splats, "FLOAT_BLENDING", blending)
        node = _node(_cloud(n_channels=n_channels), (0.0, 0.05), n_channels)
        assert bool(node.n_color_layers) is blending
        images.append(_Frame(node).draw())
    assert images[0].max() > 100
    assert np.abs(images[0] - images[1]).max() <= 1


def test_half_resolution_keeps_the_colours(way):
    node = _node(_cloud(), (0.0, 0.05), half_resolution_while_moving=True)
    frame = _Frame(node)
    still = frame.draw()
    frame.renderer.camera_moving = True
    moving = frame.draw()
    inner = (slice(6, -6), slice(6, -6))
    assert np.abs(still[inner] - moving[inner]).max() > 0
    assert np.abs(still[inner] - moving[inner]).max() <= 12


def test_a_highlight_keeps_its_colour_and_ignores_alpha_but_0(way):
    positions = [(-30, 0, 0), (-30, 0, 0), (30, 0, 0)]
    instances = _colored(positions, (255, 0, 0, 10), sigma=6.0)
    instances["color"][1, 3] = 0
    limits = (0.0, 1 / (2 * np.pi * 36))
    region = SplatRegion(
        "sphere", (-30, 0, 0), (5, 5, 5), SplatChannel((0, 1, 0), limits)
    )
    node = _node(instances)
    node.region = region
    frame = _Frame(node)
    image = frame.draw()
    y = MIDDLE[0]
    assert _close(image[y, 90], (255, 0, 0), 1)
    # One splat of mass 1 where two lie: exactly the high limit at its peak.
    assert image[y, 30][1] >= 250
    assert image[y, 30][0] == 0
    n_sums = 4 if way == "atomic" else 1
    words = frame.accumulation(n_slots=2 * n_sums)
    assert words[n_sums].sum() == pytest.approx(1.0, rel=0.03)
    assert words[0].sum() == pytest.approx(10 / 255, rel=0.03)
    # "Keep" leaves what is inside its own colour.
    node.region = region._replace(channel=None)
    image = frame.draw()
    assert _close(image[y, 30], (255, 0, 0), 1)
    assert image[y, 90].max() == 0


def test_switching_and_mixing_modes_sizes_the_targets(way):
    pixels = SIZE[0] * SIZE[1]
    # Both take 32 or 24 bytes a pixel and slot, uniform colours 8.
    vertex = 32 if way == "atomic" else 8 + 16
    node = _node(_cloud(), color_mode="uniform")
    frame = _Frame(node)
    frame.draw()
    step = frame.renderer._splat_step
    assert step.nbytes == 8 * pixels
    node.color_mode = "vertex"
    colored = frame.draw()
    assert step.nbytes == vertex * pixels
    other = _node(_colored((0, 0, 0), (0, 0, 0, 255)), color_mode="uniform")
    other.channels = (SplatChannel((0, 0, 0), FULL),)
    frame.scene.add(other)
    np.testing.assert_array_equal(frame.draw(), colored)
    node.color_mode = "uniform"
    assert _close(frame.draw()[MIDDLE], (255, 255, 255))
    if way == "blend":
        assert step._colors is None


def test_more_channels_than_blend_layers_are_added_with_atomics():
    n = _float_blend.blend_layers() + 1
    node = _node(_cloud(n_channels=n), (0.0, 0.05), n)
    assert node.n_color_layers == 0
    assert node.n_sums == 4 * n
    assert _Frame(node).draw().max() > 100


def test_densities_are_the_mass_weighted_by_alpha(way):
    instances = _cloud(n_channels=2)
    node = _node(instances, n_channels=2)
    frame = _Frame(node)
    frame.draw()
    colored = frame.renderer.splat_densities(node)
    weighted = instances.copy()
    weighted["weight"] *= instances["color"][:, 3] / np.float32(255)
    plain = _node(weighted, n_channels=2, color_mode="uniform")
    frame = _Frame(plain)
    frame.draw()
    expected = frame.renderer.splat_densities(plain)
    assert colored.shape == (SIZE[1], SIZE[0], 2)
    np.testing.assert_allclose(colored, expected, atol=1e-5 * expected.max())


def test_a_canvas_is_refused_by_the_sums_it_needs(monkeypatch):
    monkeypatch.setattr(_splats, "FLOAT_BLENDING", False)
    limits = get_shared().device.limits
    most = min(limits["max-storage-buffer-binding-size"], limits["max-buffer-size"])
    size = (1024, most // (1024 * 8 * 2))
    assert _splats.canvas_refusal(size, 1) is None
    assert "colors per splat" in _splats.canvas_refusal(size, 1, "vertex")


# ---------------------------------------------------------------------------
# Whether the GPU blends floats
# ---------------------------------------------------------------------------


class _Device:
    """A device as `_find_layers` sees it."""

    def __init__(self, features=(_float_blend.FEATURE,), error=None, nbytes=64):
        self.features = set(features)
        self.limits = {
            "max-color-attachments": 8,
            "max-color-attachment-bytes-per-sample": nbytes,
        }
        self.error = error

    def create_shader_module(self, code):
        return code

    def create_render_pipeline(self, **kwargs):
        if self.error is not None:
            raise self.error


def test_blending_needs_the_feature_and_the_format():
    assert _float_blend._find_layers(_Device(features=())) == 0
    refused = wgpu.GPUValidationError("Rgba32Float is not blendable")
    assert _float_blend._find_layers(_Device(error=refused)) == 0
    assert _float_blend._find_layers(_Device()) == 4
    assert _float_blend._find_layers(_Device(nbytes=32)) == 2


class _Adapter:
    def __init__(self, *features):
        self.features = set(features)


@pytest.mark.parametrize("offered", [True, False])
def test_the_feature_is_asked_for_where_the_adapter_has_it(monkeypatch, offered):
    helper = wgpu.utils.device.helper
    adapter = _Adapter(*([_float_blend.FEATURE] if offered else []))
    monkeypatch.setattr(helper, "_the_device", None)
    monkeypatch.setattr(helper, "_adapter_kwargs", {"adapter": adapter})
    monkeypatch.setattr(helper, "_device_kwargs", {"required_features": {"other"}})
    _float_blend.request_feature()
    wanted = {"other"} | ({_float_blend.FEATURE} if offered else set())
    assert helper._device_kwargs["required_features"] == wanted


def test_asking_never_raises_and_leaves_a_made_device_alone(monkeypatch):
    helper = wgpu.utils.device.helper
    monkeypatch.setattr(helper, "_device_kwargs", {})
    monkeypatch.setattr(helper, "_the_device", object())
    _float_blend.request_feature()
    assert helper._device_kwargs == {}

    def fail(**kwargs):
        raise RuntimeError("no adapter")

    monkeypatch.setattr(helper, "_the_device", None)
    monkeypatch.setattr(helper, "_adapter_kwargs", {})
    monkeypatch.setattr(wgpu.gpu, "request_adapter_sync", fail)
    _float_blend.request_feature()


# ---------------------------------------------------------------------------
# The in-memory visual
# ---------------------------------------------------------------------------


def _channel(**kwargs) -> GaussianSplatChannelAppearance:
    return GaussianSplatChannelAppearance(
        **({"contrast_limits": (0.0, 1e-9), "color": "#ff0000"} | kwargs)
    )


def _image(scene) -> np.ndarray:
    for field, value in (("color", (0.0, 0.0, 0.0, 1.0)), ("mode", "uniform")):
        scene.controller.update_background_field(scene.scene_id, field, value)
    return np.asarray(scene.view.widget.draw())[..., :3].astype(int)


def _brightest(image) -> np.ndarray:
    return image.reshape(-1, 3)[image.sum(axis=2).argmax()]


def test_the_memory_visual_draws_written_colours(way, monkeypatch):
    scene = GaussianSplatMemoryScene(channels={0: _channel()}, color_mode="vertex")
    scene.store.write(CENTER, colors=np.array((20, 220, 120), np.uint8))
    assert _close(_brightest(_image(scene)), (20, 220, 120), 1)
    uploads = []
    monkeypatch.setattr(
        SplatNode, "write_instances", lambda self, *a, **k: uploads.append(a)
    )
    scene.visual.appearance.color_mode = "uniform"
    assert _close(_brightest(_image(scene)), (255, 0, 0), 1)
    scene.visual.appearance.color_mode = "vertex"
    assert _close(_brightest(_image(scene)), (20, 220, 120), 1)
    assert uploads == []


def test_colours_that_were_never_written_are_white():
    scene = GaussianSplatMemoryScene(channels={0: _channel()}, color_mode="vertex")
    scene.store.write(CENTER)
    assert _close(_brightest(_image(scene)), (255, 255, 255), 1)


@pytest.mark.parametrize("mode", ["uniform", "vertex"])
def test_a_channels_alpha_scales_its_light_with_uniform_colours_alone(mode):
    images = {}
    for color, opacity in (("#ff0000", 0.5), ("#ff000080", 1.0), ("#ff0000", 1.0)):
        channel = _channel(color=color, opacity=opacity)
        scene = GaussianSplatMemoryScene(channels={0: channel}, color_mode=mode)
        scene.store.write(CENTER, colors=(1.0, 0.0, 0.0))
        images[color, opacity] = _brightest(_image(scene))[0]
    half = _srgb(0.5)
    assert abs(images["#ff0000", 0.5] - half) <= 1
    assert images["#ff0000", 1.0] == 255
    assert abs(images["#ff000080", 1.0] - (half if mode == "uniform" else 255)) <= 1


# ---------------------------------------------------------------------------
# The multiscale visual
# ---------------------------------------------------------------------------


COLOR = ColorColumns(red="r", green="g", blue="b", alpha="a")


def _colored_store(rgba, **kwargs):
    source = scenes.table()
    rgba = np.broadcast_to(np.asarray(rgba, np.uint8), (len(source["x"]), 4))
    source |= dict(zip("rgba", rgba.T, strict=True))
    return scenes.store(source, color=COLOR, **kwargs)


def _splat_scene(store, **kwargs) -> GaussianSplatScene:
    channels = {0: _channel(), 1: _channel(color="#00ff00")}
    # One slot at a pixel adds one colour: with two the light adds up.
    channels[1].visible = False
    return GaussianSplatScene(YX, store, channels=channels, **kwargs)


@pytest.mark.parametrize("level", [1, 3])
def test_the_multiscale_visual_draws_stored_colours(way, level):
    scene = _splat_scene(
        _colored_store((20, 220, 120, 255)),
        appearance={"force_level": level, "color_mode": "vertex"},
    )
    assert _close(_brightest(_image(scene)), (20, 220, 120), 1)


def test_toggling_the_mode_reads_and_uploads_nothing(way, monkeypatch):
    scene = _splat_scene(_colored_store((20, 220, 120, 255)))
    assert _close(_brightest(_image(scene)), (255, 0, 0), 1)
    reads = []
    read = type(scene.store).get_data

    async def count(self, request):
        reads.append(request)
        return await read(self, request)

    monkeypatch.setattr(type(scene.store), "get_data", count)
    for mode, color in (("vertex", (20, 220, 120)), ("uniform", (255, 0, 0))):
        scene.visual.appearance.color_mode = mode
        scene.load(reslice=False)
        assert _close(_brightest(_image(scene)), color, 1)
    assert reads == []


def test_a_store_without_colours_refuses_vertex_and_puts_it_back():
    with pytest.raises(ValueError, match="none"):
        GaussianSplatScene(YX, appearance={"color_mode": "vertex"})
    scene = GaussianSplatScene(YX)
    appearance = scene.visual.appearance
    before = _image(scene)
    with pytest.raises(Exception, match="none"):
        appearance.color_mode = "vertex"
    assert appearance.color_mode == "uniform"
    assert scene.gfx.node.color_mode == "uniform"
    np.testing.assert_array_equal(_image(scene), before)


def test_a_highlight_on_the_multiscale_visual_keeps_its_colour(way):
    scene = _splat_scene(
        _colored_store((20, 220, 120, 255)), appearance={"color_mode": "vertex"}
    )
    everything = GaussianSplatSphere(center=(15.0, 20.0, 4000.0), radius=1e4)
    scene.visual.highlight = GaussianSplatHighlight(
        shape=everything, color="#0000ff", contrast_limits=(0.0, 1e-9)
    )
    assert _close(_brightest(_image(scene)), (0, 0, 255), 1)


def test_picks_weigh_by_alpha_and_never_find_transparent_splats():
    def at_the_centre(first, second, mode="vertex"):
        colors = np.array([(255, 0, 0, first), (0, 255, 0, second)], np.uint8)
        positions = np.zeros((2, 3))
        node = _node(_colored(positions, colors, weight=[3.0, 1.0]), color_mode=mode)
        frame = _Frame(node)
        frame.draw()
        return frame.renderer.pick_splats((MIDDLE[1], MIDDLE[0]), None)

    hit = at_the_centre(51, 255)
    assert (hit.instance, hit.n_rows) == (1, 2)
    assert hit.mass_share == pytest.approx(1 / 1.6, rel=1e-3)
    hit = at_the_centre(0, 255)
    assert (hit.instance, hit.n_rows) == (1, 1)
    assert at_the_centre(0, 0) is None
    hit = at_the_centre(0, 255, mode="uniform")
    assert (hit.instance, hit.mass_share) == (0, pytest.approx(0.75))


def test_estimated_limits_count_alpha():
    def estimate(store, **kwargs):
        return estimate_contrast_limits(
            store,
            level=0,
            axis="z",
            pixel_size=4.0,
            percentile=99.0,
            transform=None,
            **kwargs,
        )

    store = _colored_store((1, 2, 3, 51))
    plain, colored = estimate(store), estimate(store, color_mode="vertex")
    assert set(plain) == set(colored) == {0, 1}
    for channel in plain:
        assert colored[channel][1] == pytest.approx(plain[channel][1] / 5)
    assert estimate(store, color_mode="uniform") == plain
    assert estimate(_colored_store((1, 2, 3, 0)), color_mode="vertex") == {}
    with pytest.raises(ValueError, match="no colours"):
        estimate(scenes.store(), color_mode="vertex")
    with pytest.raises(ValueError, match="color_mode must be"):
        estimate(store, color_mode="splat")


def test_fitting_contrast_counts_alpha():
    fitted = []
    for alpha in (255, 51):
        scene = _splat_scene(
            _colored_store((9, 9, 9, alpha)), appearance={"color_mode": "vertex"}
        )
        scene.draw()
        limits = scene.controller.fit_gaussian_splat_contrast(
            scene.visual.id, percentile=99.0
        )
        fitted.append(limits[0][1])
    assert fitted[1] == pytest.approx(fitted[0] / 5, rel=1e-3)
