"""Splats drawn at their place in the scene by `CellierRenderer`.

The renderer overrides a private pygfx method, so most of these tests draw a
real frame and read pixels: a change in pygfx shows up here.
"""

from __future__ import annotations

import gc
import json
import weakref
from pathlib import Path

import numpy as np
import pygfx as gfx
import pytest
from pygfx.renderers.wgpu.engine.shared import get_shared
from rendercanvas.offscreen import RenderCanvas

from cellier.render import _splats
from cellier.render._node_transform import set_node_matrix
from cellier.render._renderer import CellierRenderer
from cellier.render._splats import (
    FIXED_SCALE,
    INSTANCE_DTYPE,
    SplatChannel,
    SplatNode,
    SplatStep,
)

pytestmark = pytest.mark.usefixtures("offscreen_renderer")

GREEN = (0.0, 1.0, 0.0)
SIZE = (120, 100)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _instances(position, sigma=4.0, weight=1.0, channel=0) -> np.ndarray:
    """Isotropic splats of one size."""
    position = np.atleast_2d(np.asarray(position, np.float32))
    instances = np.zeros(len(position), INSTANCE_DTYPE)
    instances["position"] = position
    instances["weight"] = weight
    instances["cov_a"][:, [0, 3]] = sigma**2
    instances["cov_b"][:, 1] = sigma**2
    instances["channel"] = channel
    return instances


def _carpet(z=0.0, **kwargs) -> np.ndarray:
    """Splats on a 4-unit grid that cover the view at a uniform density."""
    ys, xs = np.mgrid[-70:71:4, -80:81:4]
    position = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], 1)
    return _instances(position, **kwargs)


#: A carpet of unit weights holds 1 / 16 localizations per square unit; with
#: these limits it is light of 0.2, an sRGB value of 124.
_CARPET_LIMITS = (0.0, 5.0 / 16.0)
_CARPET_SRGB = 124


def _carpet_node(z=0.0, color=GREEN, **kwargs) -> SplatNode:
    node = SplatNode([SplatChannel(color, _CARPET_LIMITS)], **kwargs)
    node.set_instances(_carpet(z))
    return node


def _quad(width, height, x, z, color, *, order=0, mode=None, opacity=1.0, y=0.0):
    material = gfx.MeshBasicMaterial(color=color, pick_write=True, opacity=opacity)
    if mode is not None:
        material.alpha_mode = mode
    material.depth_compare = "<="
    mesh = gfx.Mesh(gfx.plane_geometry(width, height), material)
    mesh.local.position = (x, y, z)
    mesh.render_order = order
    return mesh


def _camera() -> gfx.OrthographicCamera:
    """One world unit per pixel at `SIZE`."""
    return gfx.OrthographicCamera(*SIZE, depth_range=(-100, 100))


class _Frame:
    """An offscreen canvas drawing *objects* with a `CellierRenderer`."""

    def __init__(
        self, *objects, background=True, camera=None, size=SIZE, overlay=None
    ) -> None:
        self.canvas = RenderCanvas(size=size, pixel_ratio=1)
        self.renderer = CellierRenderer(self.canvas)
        self.renderer.pixel_scale = 1
        self.renderer.ppaa = "none"
        self.camera = _camera() if camera is None else camera
        self.scene = gfx.Scene()
        if background:
            self.scene.add(gfx.Background.from_color("#000"))
        self.scene.add(*objects)
        self.overlay = overlay
        # rendercanvas swallows what a draw raises.
        self.errors: list[BaseException] = []
        self.canvas.request_draw(self._draw)

    def _draw(self) -> None:
        try:
            if self.overlay is not None:
                self.renderer.render(self.scene, self.camera, flush=False)
                self.renderer.render(self.overlay, self.camera)
            else:
                self.renderer.render(self.scene, self.camera)
        except BaseException as exc:
            self.errors.append(exc)
            raise

    def draw(self) -> np.ndarray:
        """The frame's rgb, as ints."""
        image = self.canvas.draw()
        if self.errors:
            raise RuntimeError(f"draw failed: {self.errors[0]}") from self.errors[0]
        return np.asarray(image)[..., :3].astype(int)

    def color_target(self) -> np.ndarray:
        """The blender's colour, before anything the flush does."""
        texture = self.renderer._blender.get_texture("color")
        width, height = texture.size[:2]
        raw = get_shared().device.queue.read_texture(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"offset": 0, "bytes_per_row": 4 * width, "rows_per_image": height},
            (width, height, 1),
        )
        return np.frombuffer(raw, np.uint8).reshape(height, width, 4).astype(int)

    def accumulation(self, n_slots=1, step=1) -> np.ndarray:
        """``(slot, y, x)`` localizations per accumulation pixel, the last node's."""
        raw = get_shared().device.queue.read_buffer(
            self.renderer._splat_step._accumulation
        )
        words = np.frombuffer(raw, np.uint32).astype(float)
        width, height = (-(-n // step) for n in self.renderer._blender.size)
        words = words[: width * height * n_slots * 2].reshape(height, width, -1, 2)
        values = (words[..., 0] + 2.0**32 * words[..., 1]) / FIXED_SCALE
        return np.moveaxis(values, -1, 0)


def _close(pixel, expected, tolerance=3) -> bool:
    return bool(np.all(np.abs(np.asarray(pixel) - np.asarray(expected)) <= tolerance))


# ---------------------------------------------------------------------------
# Density
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("view", [0, 1], ids=["perspective", "orthographic"])
def test_accumulation_matches_the_stored_float64_render(view):
    path = Path(__file__).parent / "splat_accumulation.json"
    truth = json.loads(path.read_text(encoding="utf-8"))
    covariance = np.asarray(truth["covariance"])
    instances = np.zeros(len(covariance), INSTANCE_DTYPE)
    instances["position"] = truth["position"]
    instances["weight"] = truth["weight"]
    instances["channel"] = truth["channel"]
    for k, (a, b) in enumerate([(0, 0), (0, 1), (0, 2), (1, 1)]):
        instances["cov_a"][:, k] = covariance[:, a, b]
    for k, (a, b) in enumerate([(1, 2), (2, 2)]):
        instances["cov_b"][:, k] = covariance[:, a, b]
    node = SplatNode(
        [SplatChannel(GREEN, (0, 1))] * 2,
        floor_px=truth["floor_px"],
        cutoff=truth["cutoff"],
    )
    node.set_instances(instances)
    if view == 0:
        camera = gfx.PerspectiveCamera(
            50, 24 / 20, width=24, height=20, depth_range=(1, 200)
        )
        camera.local.position = (3, 2, 30)
        camera.look_at((0, 0, 0))
    else:
        camera = gfx.OrthographicCamera(24, 20, depth_range=(-100, 100))

    frame = _Frame(node, camera=camera, size=tuple(truth["size"]))
    frame.draw()

    expected = truth["views"][view]
    np.testing.assert_allclose(
        camera.camera_matrix, expected["camera_matrix"], atol=1e-6
    )
    assert _splats.target_depth(camera) == pytest.approx(expected["reference_depth"])
    image = np.asarray(expected["image"])
    # The rasterizer snaps a quad's corners to a fraction of a pixel (1/256 on
    # most adapters), which moves the narrowest of these footprints that much.
    np.testing.assert_allclose(
        frame.accumulation(n_slots=2), image, atol=2e-3 * image.max()
    )


def test_a_pixel_holds_more_than_one_u32():
    """The carry: 2**32 units are 256 localizations."""
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    node.set_instances(np.repeat(_instances((0, 0, 0), sigma=4.0, weight=50.0), 4000))
    frame = _Frame(node)
    frame.draw()
    values = frame.accumulation()[0]
    assert values.max() > 5 * 2.0**32 / FIXED_SCALE
    assert values.sum() == pytest.approx(200_000, rel=1e-3)


def test_a_fragment_adds_more_than_one_u32():
    """One splat whose mass in a pixel is already over 256 localizations."""
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    node.set_instances(_instances((0.5, 0.5, 0), sigma=0.01, weight=10_000.0))
    frame = _Frame(node)
    frame.draw()
    assert frame.accumulation().max() > 4 * 2.0**32 / FIXED_SCALE
    assert frame.accumulation().sum() == pytest.approx(10_000, rel=0.03)


def test_light_is_mapped_from_both_u32():
    weight = 100_000.0
    node = SplatNode([SplatChannel(GREEN, (0.0, weight * 5.0 / 16.0))])
    node.set_instances(_carpet(weight=weight))
    frame = _Frame(node)
    assert _close(frame.draw()[50, 60], (0, _CARPET_SRGB, 0))
    assert frame.accumulation()[0, 50, 60] > 2.0**32 / FIXED_SCALE


@pytest.mark.parametrize("sigma", [0.001, 0.3, 5.0])
def test_mass_does_not_depend_on_the_size_of_a_splat(sigma):
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    node.set_instances(_instances((0.3, 0.2, 0), sigma=sigma, weight=3.0))
    frame = _Frame(node)
    frame.draw()
    assert frame.accumulation().sum() == pytest.approx(3.0, rel=0.03)


def test_limits_are_densities_per_square_world_unit():
    """The same limits give the same light at another zoom."""
    for scale in (1.0, 0.5):
        camera = gfx.OrthographicCamera(
            SIZE[0] * scale, SIZE[1] * scale, depth_range=(-100, 100)
        )
        frame = _Frame(_carpet_node(), camera=camera)
        assert _close(frame.draw()[50, 60], (0, _CARPET_SRGB, 0))


def test_density_is_the_same_at_every_depth_under_perspective():
    lights = []
    for z in (-30.0, 0.0, 15.0):
        camera = gfx.PerspectiveCamera(50, 1.2, depth_range=(1, 1000))
        camera.width, camera.height = 40, 40
        camera.local.position = (0, 0, 0.5 / np.tan(np.radians(25)) * 40)
        frame = _Frame(_carpet_node(z), camera=camera)
        lights.append(frame.draw()[50, 60])
    assert all(_close(light, (0, _CARPET_SRGB, 0), 4) for light in lights), lights


def test_depth_falloff_dims_what_is_behind_the_target():
    camera = gfx.PerspectiveCamera(50, 1.2, depth_range=(1, 1000))
    camera.width, camera.height = 40, 40
    camera.local.position = (0, 0, 0.5 / np.tan(np.radians(25)) * 40)
    plain = _Frame(_carpet_node(-40.0), camera=camera).draw()[50, 60, 1]
    dimmed = _Frame(_carpet_node(-40.0, depth_falloff=1.0), camera=camera)
    assert dimmed.draw()[50, 60, 1] < plain - 20


def test_extra_variance_widens_a_splat():
    node = SplatNode([SplatChannel(GREEN, (0, 1))], extra_variance=(64.0, 0.0, 0.0))
    node.set_instances(_instances((0, 0, 0), sigma=2.0))
    frame = _Frame(node)
    frame.draw()
    values = frame.accumulation()[0]
    xs, ys = np.arange(SIZE[0]) + 0.5 - 60, np.arange(SIZE[1]) + 0.5 - 50
    spread_x = np.sqrt((values.sum(0) * xs**2).sum() / values.sum())
    spread_y = np.sqrt((values.sum(1) * ys**2).sum() / values.sum())
    assert spread_x / spread_y == pytest.approx(
        np.sqrt((4 + 64 + 0.36) / (4 + 0.36)), rel=0.05
    )


def test_the_node_transform_moves_and_shears_the_footprint():
    """A splat under a transform is the splat of the transformed covariance."""
    matrix = np.eye(4)
    matrix[:3, :3] = [[2.0, 0.5, 0.0], [0.0, 0.8, 0.3], [0.1, 0.0, 1.0]]
    matrix[:3, 3] = (7.0, -5.0, 2.0)
    moved = SplatNode([SplatChannel(GREEN, (0, 1))])
    moved.set_instances(_instances((1.0, 2.0, 3.0), sigma=4.0))
    set_node_matrix(moved, matrix)
    cov = 16.0 * matrix[:3, :3] @ matrix[:3, :3].T
    direct_instances = _instances(matrix[:3, :3] @ (1.0, 2.0, 3.0) + matrix[:3, 3])
    direct_instances["cov_a"] = [cov[0, 0], cov[0, 1], cov[0, 2], cov[1, 1]]
    direct_instances["cov_b"] = [cov[1, 2], cov[2, 2]]
    direct = SplatNode([SplatChannel(GREEN, (0, 1))])
    direct.set_instances(direct_instances)
    frames = [_Frame(moved), _Frame(direct)]
    for frame in frames:
        frame.draw()
    a, b = (frame.accumulation() for frame in frames)
    np.testing.assert_allclose(a, b, atol=1e-5 * b.max())


def test_a_hidden_channel_draws_nothing_and_takes_no_slot():
    instances = np.concatenate([_carpet(channel=0), _carpet(channel=1)])
    node = SplatNode(
        [
            SplatChannel((1.0, 0.0, 0.0), _CARPET_LIMITS, visible=False),
            SplatChannel(GREEN, _CARPET_LIMITS),
        ]
    )
    node.set_instances(instances)
    frame = _Frame(node)
    assert _close(frame.draw()[50, 60], (0, _CARPET_SRGB, 0))
    assert frame.renderer._splat_step.nbytes == SIZE[0] * SIZE[1] * 8
    node.channels = (
        SplatChannel((1.0, 0.0, 0.0), _CARPET_LIMITS),
        SplatChannel(GREEN, _CARPET_LIMITS, opacity=0.0),
    )
    assert _close(frame.draw()[50, 60], (_CARPET_SRGB, 0, 0))
    assert frame.renderer._splat_step.nbytes == 2 * SIZE[0] * SIZE[1] * 8


def test_only_the_runs_are_drawn():
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    node.set_instances(_instances(np.zeros((10, 3)), sigma=3.0))
    node.runs = ((0, 2), (7, 1))
    frame = _Frame(node)
    frame.draw()
    assert frame.accumulation().sum() == pytest.approx(3.0, rel=0.01)


def test_a_splat_without_weight_is_culled():
    weights = np.array([1.0, 0.0, -1.0, np.nan, 1.0], np.float32)
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    node.set_instances(_instances(np.zeros((5, 3)), sigma=3.0, weight=weights))
    frame = _Frame(node)
    frame.draw()
    assert frame.accumulation().sum() == pytest.approx(2.0, rel=0.01)


# ---------------------------------------------------------------------------
# Place in the draw order
# ---------------------------------------------------------------------------


def test_order_among_opaque_and_translucent_objects():
    frame = _Frame(
        _quad(30, 100, -40, 50, "#f00"),
        _quad(30, 100, 0, -50, "#f00"),
        _quad(30, 100, 40, 50, "#f00", order=5, mode="blend", opacity=0.5),
        _carpet_node(),
    )
    image = frame.draw()
    assert _close(image[50, 20], (255, 0, 0)), "an opaque object in front hides"
    assert _close(image[50, 60], (255, _CARPET_SRGB, 0)), "one behind is added to"
    # Half red over (0, 0.2, 0): linear (0.5, 0.1, 0).
    assert _close(image[50, 100], (188, 89, 0)), "a later translucent one covers"
    assert _close(image[50, 41], (0, _CARPET_SRGB, 0))


def test_render_order_decides_without_the_depth_test():
    """A 2D view: everything at one depth, some of it writing depth."""
    for order, marker in ((1, (255, 0, 0)), (3, (255, _CARPET_SRGB, 0))):
        node = _carpet_node(depth_test=False)
        node.render_order = order
        image = _Frame(
            _quad(100, 80, 0, 0, "#444", order=0, mode="blend"),
            _quad(30, 30, 0, 0, "#f00", order=2, mode="blend"),
            node,
        ).draw()
        assert _close(image[50, 60], marker)
        assert image[50, 30, 1] > _CARPET_SRGB + 10, "added to the image below"


def test_over_weighted_blending():
    image = _Frame(
        _quad(60, 60, 0, 0, "#f00", mode="weighted_blend"), _carpet_node()
    ).draw()
    assert _close(image[50, 60], (255, _CARPET_SRGB, 0))
    assert _close(image[5, 5], (0, _CARPET_SRGB, 0))


def test_an_overlay_stays_on_top():
    overlay = gfx.Scene()
    overlay.add(_quad(120, 20, 0, 0, "#00f", y=-40))
    image = _Frame(_carpet_node(), overlay=overlay).draw()
    assert _close(image[90, 60], (0, 0, 255))
    assert _close(image[50, 60], (0, _CARPET_SRGB, 0))


def test_splats_leave_picking_to_what_is_under_them():
    quad = _quad(60, 60, 0, -10, "#f00")
    frame = _Frame(quad, _carpet_node())
    frame.draw()
    assert frame.renderer.get_pick_info((60, 50))["world_object"] is quad
    assert frame.renderer.get_pick_info((5, 5))["world_object"] is None


def test_several_nodes_share_the_accumulation_and_each_is_added():
    nodes = [_carpet_node(), _carpet_node(color=(1.0, 0.0, 0.0))]
    two = SplatNode([SplatChannel((0.0, 0.0, 1.0), _CARPET_LIMITS)] * 2)
    two.set_instances(_carpet())
    frame = _Frame(*nodes, two)
    image = frame.draw()
    assert _close(image[50, 60], (_CARPET_SRGB, _CARPET_SRGB, _CARPET_SRGB))
    # Room for the widest of them, not for all.
    assert frame.renderer._splat_step.nbytes == 2 * SIZE[0] * SIZE[1] * 8


def test_an_object_between_two_nodes():
    """The order holds for every cut of the scene, not only the first."""
    first, second = _carpet_node(), _carpet_node(color=(1.0, 0.0, 0.0))
    second.render_order = 2
    quad = _quad(40, 40, 0, 0, "#00f", order=1, mode="blend")
    quad.material.depth_write = False
    image = _Frame(first, quad, second).draw()
    assert _close(image[50, 60], (_CARPET_SRGB, 0, 255))
    assert _close(image[5, 5], (_CARPET_SRGB, _CARPET_SRGB, 0))


def test_shadow_maps_are_drawn_once_a_frame(monkeypatch):
    """Cutting the scene in parts does not repeat what belongs to the frame."""
    from pygfx.renderers.wgpu.engine import renderer as pygfx_renderer

    calls = []
    original = pygfx_renderer.render_shadow_maps

    def render_shadow_maps(*args) -> None:
        calls.append(args)
        original(*args)

    monkeypatch.setattr(pygfx_renderer, "render_shadow_maps", render_shadow_maps)
    light = gfx.DirectionalLight()
    light.local.position = (0, 0, 50)
    light.cast_shadow = True
    quad = _quad(30, 30, 0, -10, "#f00")
    quad.cast_shadow = True
    frame = _Frame(light, quad, _carpet_node(), _carpet_node())
    frame.draw()
    assert len(calls) == 1


def test_a_node_with_nothing_to_draw_costs_no_step(monkeypatch):
    calls = []
    monkeypatch.setattr(SplatStep, "encode", lambda *a, **k: calls.append(a))
    empty = SplatNode([SplatChannel(GREEN, (0, 1))])
    hidden = _carpet_node()
    hidden.visible = False
    no_channel = _carpet_node()
    no_channel.channels = (no_channel.channels[0]._replace(visible=False),)
    frame = _Frame(empty, hidden, no_channel)
    frame.draw()
    assert calls == []


# ---------------------------------------------------------------------------
# Clearing, sizes, resources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("depth_test", [True, False])
def test_nothing_drawn_before_the_splats(background, depth_test):
    """The targets are cleared each frame even when no pass of pygfx does it."""
    frame = _Frame(_carpet_node(depth_test=depth_test), background=background)
    for _ in range(3):
        frame.draw()
        assert _close(frame.color_target()[50, 60, :3], (0, _CARPET_SRGB, 0))


def test_nothing_drawn_at_all_before_or_after_the_first_frame():
    """The first splats of a frame may be drawn after an empty frame."""
    node = _carpet_node()
    frame = _Frame(node, background=False)
    frame.draw()
    node.visible = False
    frame.draw()
    node.visible = True
    frame.draw()
    assert _close(frame.color_target()[50, 60, :3], (0, _CARPET_SRGB, 0))


def test_light_on_a_transparent_target_has_alpha():
    frame = _Frame(_carpet_node(), background=False)
    frame.draw()
    assert frame.color_target()[50, 60, 3] == pytest.approx(0.2 * 255, abs=2)


def test_two_canvases_draw_one_node():
    node = _carpet_node()
    quad = _quad(40, 40, 0, 50, "#f00")
    wide = gfx.OrthographicCamera(60, 50, depth_range=(-100, 100))
    frames = [_Frame(node, quad), _Frame(node, quad, size=(90, 75), camera=wide)]
    # An object has one parent, so the scene is shared, as a cellier scene's
    # canvases share it.
    frames[0].scene = frames[1].scene
    for _ in range(2):
        a, b = (frame.draw() for frame in frames)
        assert _close(a[50, 60], (255, 0, 0))
        assert _close(a[5, 5], (0, _CARPET_SRGB, 0))
        assert _close(b[37, 45], (255, 0, 0))
        assert _close(b[2, 2], (0, _CARPET_SRGB, 0))


def test_resizing_the_canvas():
    node = _carpet_node()
    frame = _Frame(node)
    sizes = [SIZE, (60, 50), (240, 200)]
    for width, height in sizes:
        frame.canvas.set_logical_size(width, height)
        image = frame.draw()
        assert image.shape[:2] == (height, width)
        assert _close(image[height // 2, width // 2], (0, _CARPET_SRGB, 0))
        assert frame.renderer._splat_step.nbytes == width * height * 8


def test_instances_must_have_the_dtype():
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    with pytest.raises(TypeError, match="INSTANCE_DTYPE"):
        node.set_instances(np.zeros((3, 4)))


def test_bounds_follow_the_instances():
    node = SplatNode([SplatChannel(GREEN, (0, 1))])
    assert node.get_bounding_box() is None
    node.set_instances(_instances([(0, 1, 2), (5, -1, 3)]))
    np.testing.assert_allclose(node.get_bounding_box(), [(0, -1, 2), (5, 1, 3)])
    node.set_instances(_instances(np.zeros((0, 3))))
    assert node.get_bounding_box() is None
    assert not node.draws_something


def test_replacing_and_closing_free_the_buffers(monkeypatch):
    destroyed = []
    buffer_class = type(get_shared().device.create_buffer(size=4, usage=4))
    original = buffer_class.destroy

    def destroy(self) -> None:
        destroyed.append(self)
        original(self)

    monkeypatch.setattr(buffer_class, "destroy", destroy)
    node = _carpet_node()
    frame = _Frame(node)
    frame.draw()
    first = node._instances
    node.set_instances(_carpet())
    assert first in destroyed
    node.close()
    assert len(destroyed) == 4  # both instance buffers and two uniforms
    accumulation = frame.renderer._splat_step._accumulation
    frame.renderer.close()
    assert accumulation in destroyed
    # The node is gone; the renderer still draws.
    assert _close(frame.draw()[50, 60], (0, 0, 0))


def test_a_dropped_node_is_freed():
    node = _carpet_node()
    frame = _Frame(node)
    frame.draw()
    frame.scene.remove(node)
    ref = weakref.ref(node)
    node.close()
    del node
    for _ in range(3):
        frame.draw()
    gc.collect()
    assert ref() is None


# ---------------------------------------------------------------------------
# Half resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [SIZE, (121, 99)])
def test_half_resolution_keeps_the_light(size):
    camera = gfx.OrthographicCamera(*size, depth_range=(-100, 100))
    node = _carpet_node(half_resolution_while_moving=True)
    frame = _Frame(node, camera=camera, size=size)
    still = frame.draw()
    frame.renderer.camera_moving = True
    moving = frame.draw()
    assert frame.accumulation(step=2).shape == (
        1,
        (size[1] + 1) // 2,
        (size[0] + 1) // 2,
    )
    inner = (slice(6, -6), slice(6, -6))
    assert np.abs(still[inner] - moving[inner]).max() <= 4
    frame.renderer.camera_moving = False
    assert np.abs(still - frame.draw()).max() == 0


def test_half_resolution_does_not_shift_a_splat():
    node = SplatNode(
        [SplatChannel(GREEN, (0, 0.02))], half_resolution_while_moving=True
    )
    node.set_instances(_instances((10.0, -6.0, 0.0), sigma=6.0))
    frame = _Frame(node, size=(121, 99), camera=gfx.OrthographicCamera(121, 99))
    frame.camera.depth_range = (-100, 100)
    centres = []
    for moving in (False, True):
        frame.renderer.camera_moving = moving
        light = (frame.draw()[..., 1] / 255.0) ** 2.2
        ys, xs = np.mgrid[: light.shape[0], : light.shape[1]] + 0.5
        centres.append(
            [(light * ys).sum() / light.sum(), (light * xs).sum() / light.sum()]
        )
    np.testing.assert_allclose(centres[0], centres[1], atol=0.05)
    np.testing.assert_allclose(centres[0], (49.5 + 6.0, 60.5 + 10.0), atol=0.05)


def test_half_resolution_only_where_asked_for():
    frame = _Frame(_carpet_node())
    still = frame.draw()
    frame.renderer.camera_moving = True
    assert np.abs(still - frame.draw()).max() == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_half_resolution_reaches_the_edge_of_an_object_in_front(side):
    """Splats are not cut away beside an edge that falls inside an
    accumulation pixel."""
    node = _carpet_node(half_resolution_while_moving=True)
    # An edge at pixel column 61 (left) or 59 (right).
    frame = _Frame(_quad(61, 100, side * 29.5, 50, "#f00"), node)
    frame.renderer.camera_moving = True
    image = frame.draw()
    assert _close(image[50, 60 + side * 20], (255, 0, 0))
    assert _close(image[50, 61 if side < 0 else 58], (0, _CARPET_SRGB, 0))


# ---------------------------------------------------------------------------
# A cellier canvas
# ---------------------------------------------------------------------------


@pytest.fixture
def splat_scene(controller, offscreen_renderer):
    """A scene with one canvas and a carpet in its pygfx scene."""
    scene = controller.add_scene(displayed_axes=("z", "y", "x"), name="scene")
    canvas = controller.add_canvas(scene_id=scene.id, canvas_size=SIZE)
    canvas_id = getattr(canvas, "id", controller.get_canvas_ids(scene.id)[0])
    canvas_view = controller.get_canvas_view(canvas_id)
    controller.update_background_field(scene.id, "color", (0.0, 0.0, 0.0, 1.0))
    controller.update_background_field(scene.id, "mode", "uniform")
    node = _carpet_node(half_resolution_while_moving=True)
    canvas_view._get_scene_fn(scene.id).add(node)
    camera = canvas_view.camera
    camera.local.position = (0, 0, 60)
    camera.look_at((0, 0, 0))
    camera.width = camera.height = 2 * 60 * np.tan(np.radians(camera.fov / 2))
    return canvas_id, canvas_view, node


def test_a_capture_holds_the_splats(controller, splat_scene):
    canvas_id, canvas_view, _ = splat_scene
    first = controller.screenshot(canvas_id, size=SIZE)
    assert _close(first[50, 60, :3], (0, _CARPET_SRGB, 0))
    # A picture taken while the camera moves is drawn in full.
    canvas_view.camera_moving = True
    assert np.array_equal(first, controller.screenshot(canvas_id, size=SIZE))


def test_the_canvas_tells_the_renderer_that_the_camera_moves(
    controller, splat_scene, monkeypatch
):
    canvas_id, canvas_view, _ = splat_scene
    renderer = canvas_view._renderer
    # The frame that sees the camera the fixture set ends that motion itself.
    canvas_view._draw_frame_inner()
    seen = []
    monkeypatch.setattr(
        type(renderer),
        "render",
        lambda self, *args, **kwargs: seen.append(self.camera_moving),
    )
    for moving, capture in ((True, False), (False, False), (True, True)):
        controller._render_manager.set_camera_moving(canvas_id, moving)
        canvas_view.is_capture = capture
        canvas_view._draw_frame_inner()
    assert seen == [True, False, False]


def test_closing_a_canvas_frees_the_splat_targets(controller, splat_scene, monkeypatch):
    closed = []
    monkeypatch.setattr(CellierRenderer, "close", lambda self: closed.append(self))
    _, canvas_view, _ = splat_scene
    canvas_view.close()
    assert closed == [canvas_view._renderer]
