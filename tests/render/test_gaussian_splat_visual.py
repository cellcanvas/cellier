"""The Gaussian splat visual, drawn through the controller."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.data import ColorColumns, build_levels, estimate_contrast_limits
from cellier.data.gaussian_splat._grid import PAGE_ROWS
from cellier.events import (
    ChannelAppearanceChangedEvent,
    GaussianSplatContrastFitUpdateEvent,
    GaussianSplatHighlightUpdateEvent,
    GaussianSplatPickEvent,
)
from cellier.render._splat_pick import rows_at
from cellier.render._splats import INSTANCE_DTYPE
from cellier.visuals import (
    GaussianSplatBox,
    GaussianSplatChannelAppearance,
    GaussianSplatHighlight,
    GaussianSplatSphere,
    MultiscaleGaussianSplatRenderConfig,
    MultiscaleGaussianSplatVisual,
)
from tests.render import _gaussian_splat_scene as scenes
from tests.render._gaussian_splat_scene import GaussianSplatScene, clipping_plane

pytestmark = pytest.mark.usefixtures("offscreen_renderer")

REFERENCE = json.loads(
    Path(__file__).with_name("gaussian_splat_pixels.json").read_text(encoding="utf-8")
)
ZYX, YX = ("z", "y", "x"), ("y", "x")


def _channel(**kwargs) -> GaussianSplatChannelAppearance:
    defaults = {"contrast_limits": (0.0, 0.01), "color": "#ff0000"}
    return GaussianSplatChannelAppearance(**(defaults | kwargs))


def _light(scene) -> float:
    scene.draw()
    return float(scene.accumulation().sum())


# ---------------------------------------------------------------------------
# What is drawn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(scenes.CASES))
def test_the_picture_matches_the_stored_float64_render(name):
    scene = scenes.scene(name)
    scene.draw()
    draw = scene.view._renderer._splat_draws[0]
    expected = REFERENCE[name]
    np.testing.assert_allclose(
        draw.clip_from_data, expected["matrix"], rtol=1e-6, atol=1e-9
    )
    assert draw.reference == pytest.approx(expected["reference_depth"])
    image = np.asarray(expected["image"]).reshape(2, scenes.SIZE[1], scenes.SIZE[0])
    # The rasterizer snaps a quad's corners to a fraction of a pixel.
    np.testing.assert_allclose(scene.accumulation(), image, atol=3e-3 * image.max())


@pytest.mark.parametrize("level", [0, 2])
def test_colours_reach_the_gpu_and_change_nothing_drawn(level):
    source = scenes.table()
    colors = np.random.default_rng(0).integers(0, 256, (len(source["x"]), 4), np.uint8)
    names = ("red", "green", "blue", "alpha")
    colored = scenes.store(
        source | dict(zip(names, colors.T, strict=True)),
        color=ColorColumns(**{name: name for name in names}),
    )
    frames = []
    for data in (scenes.store(source), colored):
        scene = GaussianSplatScene(YX, data, appearance={"force_level": level + 1})
        frames.append((scene.draw(), scene.accumulation()))
        pool = scene.gfx.pool
        raw = get_shared().device.queue.read_buffer(pool.buffer)
        instances = np.frombuffer(raw, INSTANCE_DTYPE).reshape(-1, PAGE_ROWS)
        n_pages = 0
        for slot in np.flatnonzero(pool.slot_key >= 0):
            k, brick, page = (
                int(v[0]) for v in pool.index.unpack(pool.slot_key[[slot]])
            )
            assert page == 0
            if k != level:
                continue
            table = data.bricks(k)
            run = slice(table.starts[brick], table.starts[brick] + table.counts[brick])
            got = instances[slot][: table.counts[brick]]["color"]
            want = np.full_like(got, 255)
            if data is colored:
                columns = data.levels[k].columns
                want = np.column_stack([columns[name][run] for name in names])
            np.testing.assert_array_equal(got, want)
            n_pages += 1
        assert n_pages
    for a, b in zip(*frames, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_full_projection_ignores_the_depth_slider():
    scene = GaussianSplatScene(YX)
    before = _light(scene)
    keys = scene.gfx.pool.plan.keys
    scene.controller.update_slice_indices(scene.scene_id, {1: 500.0})
    scene.load(reslice=False)
    assert _light(scene) == pytest.approx(before, rel=1e-6)
    assert np.array_equal(scene.gfx.pool.plan.keys, keys)


def test_a_sliced_axis_follows_its_slider_and_its_thickness():
    scene = GaussianSplatScene(YX)
    table = scenes.table()
    n = [int((table["t"] == step).sum()) for step in (0, 1)]
    assert _light(scene) == pytest.approx(n[0], rel=0.02)
    scene.controller.update_slice_indices(scene.scene_id, {0: 1.0})
    scene.load(reslice=False)
    assert _light(scene) == pytest.approx(n[1], rel=0.02)
    scene.controller.update_thickness(scene.scene_id, {0: 1.5})
    scene.load(reslice=False)
    assert _light(scene) == pytest.approx(sum(n), rel=0.02)


def test_a_slab_without_thickness_draws_nothing_and_says_so_once():
    with pytest.warns(RuntimeWarning, match="thickness is 0") as caught:
        scene = GaussianSplatScene(YX, appearance={"depth_projection": "slab"})
        scene.load()
    assert len([w for w in caught if "thickness is 0" in str(w.message)]) == 1
    assert not scene.gfx.node.draws_something


def test_a_slab_over_everything_is_the_full_projection():
    full = _light(GaussianSplatScene(YX))
    slab = GaussianSplatScene(YX, slab=("z", 60.0, 1.0e4))
    assert _light(slab) == pytest.approx(full, rel=1e-3)


def test_two_clips_on_one_plane_share_the_light():
    plane = (0.0, 0.0, 1.0, 0.0)
    whole = _light(GaussianSplatScene(YX))
    sides = [
        GaussianSplatScene(YX, clip=(np.multiply(plane, sign), sign * 22.0))
        for sign in (1, -1)
    ]
    assert sum(_light(s) for s in sides) == pytest.approx(whole, rel=2e-3)


def test_a_clipping_plane_on_the_steps_keeps_whole_steps():
    scene = GaussianSplatScene(YX)
    scene.controller.update_thickness(scene.scene_id, {0: 1.5})
    scene.visual.clipping_planes = (
        clipping_plane(scene.store, (1.0, 0.0, 0.0, 0.0), 0.5),
    )
    scene.load()
    n = int((scenes.table()["t"] == 1).sum())
    assert _light(scene) == pytest.approx(n, rel=0.02)


def test_a_transform_reads_and_uploads_nothing():
    scene = GaussianSplatScene(ZYX)
    scene.draw()
    uploads = []
    scene.gfx.pool.write = lambda *args: uploads.append(args)
    first = scene.matrix
    matrix = np.diag((1.0, 2.0, 1.0, 0.5, 1.0))
    matrix[:-1, -1] = (0.0, 35.0, -400.0, 1000.0)
    model = scene.controller._model.scenes[scene.scene_id]
    scene.visual.transform = scenes.bind(scene.store, model, matrix)
    scene.load(reslice=False)
    scene.draw()
    assert not uploads
    assert not np.allclose(first, scene.matrix)


def test_limits_do_not_depend_on_the_units_of_the_world():
    pictures = []
    for unit in (1.0, 1000.0):
        scene = GaussianSplatScene(
            YX, transform=np.diag((1.0, unit, unit, unit, 1.0)), size=(64, 48)
        )
        pictures.append(scene.draw())
    assert np.abs(pictures[0] - pictures[1]).max() <= 2
    assert pictures[0].max() > 50


def test_limits_are_per_square_data_unit_under_unequal_scales():
    scene = GaussianSplatScene(YX)
    scale = np.prod(scenes.SCALE[1:]) ** (1 / 3)
    for drawn in scene.gfx.node.channels:
        assert drawn.limits == pytest.approx((0.0, 0.01 / scale**2))


# ---------------------------------------------------------------------------
# Channels, highlight, appearance
# ---------------------------------------------------------------------------


def test_a_channel_that_is_not_declared_is_not_loaded():
    scene = GaussianSplatScene(YX, channels={1: _channel()})
    table = scenes.table()
    n = int(((table["t"] == 0) & (table["channel"] == 1)).sum())
    assert _light(scene) == pytest.approx(n, rel=0.02)
    level, brick, _ = scene.gfx.index.unpack(scene.gfx.pool.plan.keys)
    series = [scene.gfx.index.series[k][b] for k, b in zip(level, brick, strict=True)]
    assert {s // scene.gfx.index.n_steps for s in series} == {1}


def test_showing_a_channel_loads_it():
    scene = GaussianSplatScene(
        YX, channels={0: _channel(), 1: _channel(visible=False, color="#00ff00")}
    )
    alone = _light(scene)
    scene.visual.channels[1].visible = True
    scene.load(reslice=False)
    assert _light(scene) > alone * 1.3


def test_channel_fields_reach_the_node():
    scene = GaussianSplatScene(YX)
    scene.visual.channels[0].color = "#0000ff"
    scene.visual.channels[0].opacity = 0.5
    scene.visual.channels[0].contrast_limits = (0.001, 0.02)
    drawn = scene.gfx.node.channels[0]
    assert drawn.color == pytest.approx((0.0, 0.0, 1.0))
    assert drawn.opacity == 0.5
    assert drawn.limits[1] / drawn.limits[0] == pytest.approx(20)


def test_replaced_channels_are_drawn_and_heard():
    scene = GaussianSplatScene(YX, channels={0: _channel()})
    scene.visual.channels = {1: _channel(color="#00ff00")}
    scene.load(reslice=False)
    assert scene.gfx.node.visible_channels == (1,)
    scene.visual.channels[1].visible = False
    scene.load(reslice=False)
    assert not scene.gfx.node.draws_something


def test_more_visible_channels_than_asked_for_are_refused():
    channels = {0: _channel(), 1: _channel(visible=False)}
    config = MultiscaleGaussianSplatRenderConfig(max_channels=1)
    with pytest.raises(ValueError, match="max_channels is 1"):
        GaussianSplatScene(
            YX, channels={0: _channel(), 1: _channel()}, render_config=config
        )
    scene = GaussianSplatScene(YX, channels=channels, render_config=config)
    with pytest.raises(Exception, match="max_channels is 1"):
        scene.visual.channels[1].visible = True
    assert scene.visual.channels[1].visible is False
    with pytest.raises(ValueError, match="max_channels is 1"):
        scene.visual.channels = {0: _channel(), 1: _channel()}


def test_unknown_channels_are_refused_and_put_back():
    with pytest.raises(ValueError, match=r"\[7\]"):
        GaussianSplatScene(YX, channels={7: _channel()})
    scene = GaussianSplatScene(YX)
    with pytest.raises(Exception, match=r"\[7\]"):
        scene.visual.channels = {7: _channel()}
    assert set(scene.visual.channels) == {0, 1}


@pytest.mark.parametrize("extra", [(1.0,), (1.0, 2.0), (1.0, 2.0, 3.0, 4.0, 5.0)])
def test_extra_sigma_of_another_length_is_refused_and_put_back(extra):
    with pytest.raises(ValueError, match="3 downsampled axes"):
        GaussianSplatScene(ZYX, appearance={"extra_sigma": extra})
    good = (1.0, 2.0, 3.0)
    scene = GaussianSplatScene(ZYX, appearance={"extra_sigma": good})
    appearance, node = scene.visual.appearance, scene.gfx.node
    with pytest.raises(Exception, match="3 downsampled axes"):
        appearance.extra_sigma = extra
    assert appearance.extra_sigma == good
    assert node.extra_variance == (1.0, 4.0, 9.0)
    # Later changes still arrive.
    appearance.cutoff = 2.5
    assert node.cutoff == 2.5
    appearance.extra_sigma = None
    assert node.extra_variance == (0.0, 0.0, 0.0)


def test_depth_projection_applies_without_a_reslice_asked_for():
    slab = ("z", 60.0, 5.0)
    scene = GaussianSplatScene(YX, slab=slab)
    in_slab, in_all = _light(scene), _light(GaussianSplatScene(YX))
    assert 0 < in_slab < 0.9 * in_all
    for mode, expected in (("full", in_all), ("slab", in_slab)):
        scene.visual.appearance.depth_projection = mode
        scene.load(reslice=False)
        assert _light(scene) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    "shape",
    [
        GaussianSplatSphere(center=(15.0, 20.0, 4000.0), radius=30.0),
        GaussianSplatBox(low=(-50.0, 0.0, 3900.0), high=(80.0, 40.0, 4050.0)),
    ],
)
def test_a_highlight_takes_what_is_inside(shape):
    table = scenes.table()
    now = table["t"] == 0
    p = np.column_stack([table[a] for a in "zyx"])
    if isinstance(shape, GaussianSplatSphere):
        inside = np.linalg.norm(p - shape.center, axis=1) <= shape.radius
    else:
        inside = ((p >= shape.low) & (p <= shape.high)).all(axis=1)
    n = int((now & inside).sum())
    assert 3 < n < now.sum() - 3
    scene = GaussianSplatScene(YX, appearance={"force_level": 1})
    scene.visual.highlight = GaussianSplatHighlight(
        shape=shape, color="white", contrast_limits=(0.0, 0.02)
    )
    scene.draw()
    light = scene.accumulation().sum(axis=(1, 2))
    assert len(light) == 3
    assert light[2] == pytest.approx(n, rel=0.02)
    assert light.sum() == pytest.approx(now.sum(), rel=0.02)

    scene.visual.highlight = GaussianSplatHighlight(shape=shape, mode="keep")
    scene.draw()
    light = scene.accumulation().sum(axis=(1, 2))
    assert len(light) == 2
    assert light.sum() == pytest.approx(n, rel=0.02)

    scene.visual.highlight = None
    assert _light(scene) == pytest.approx(now.sum(), rel=0.02)


def test_a_highlight_of_another_rank_is_refused_and_put_back():
    flat = GaussianSplatHighlight(
        shape=GaussianSplatSphere(center=(0.0, 0.0), radius=1.0), mode="keep"
    )
    with pytest.raises(ValueError, match="3 downsampled axes"):
        GaussianSplatScene(YX, highlight=flat)
    scene = GaussianSplatScene(YX)
    with pytest.raises(Exception, match="3 downsampled axes"):
        scene.visual.highlight = flat
    assert scene.visual.highlight is None


def test_appearance_reaches_the_node():
    scene = GaussianSplatScene(ZYX)
    appearance, node = scene.visual.appearance, scene.gfx.node
    appearance.floor_px = 1.5
    appearance.cutoff = 2.5
    appearance.depth_falloff = 1.0
    appearance.extra_sigma = (1.0, 2.0, 3.0)
    appearance.render_order = 4
    assert (node.floor_px, node.cutoff, node.depth_falloff) == (1.5, 2.5, 1.0)
    assert node.extra_variance == (1.0, 4.0, 9.0)
    assert node.render_order == 4
    assert (node.camera_motion, node.half_resolution_while_moving) == ("coarse", False)
    appearance.camera_motion = "half_resolution"
    assert node.half_resolution_while_moving
    appearance.camera_motion = "full"
    assert not node.half_resolution_while_moving
    assert node.material.depth_test
    appearance.depth_test = False
    assert not node.material.depth_test


def test_a_2d_view_keeps_its_level_while_the_camera_moves():
    scene = GaussianSplatScene(YX)
    assert scene.visual.appearance.camera_motion == "coarse"
    node = scene.gfx.node
    assert (node.camera_motion, node.half_resolution_while_moving) == (
        "half_resolution",
        True,
    )
    # Toggled while live, both ways.
    scene.controller.set_displayed_axes(scene.scene_id, (1, 2, 3))
    scene.load()
    assert (node.camera_motion, node.half_resolution_while_moving) == ("coarse", False)
    assert node.material.depth_test
    scene.controller.set_displayed_axes(scene.scene_id, (2, 3))
    scene.load()
    assert node.camera_motion == "half_resolution"
    scene.visual.appearance.camera_motion = "full"
    assert (node.camera_motion, node.half_resolution_while_moving) == ("full", False)


def test_motion_draws_two_levels_up_by_default():
    loading = MultiscaleGaussianSplatRenderConfig().loading
    assert (loading.backstop_level, loading.intermediate_offsets) == (6, (2,))


def test_the_depth_test_is_for_3d_views_only():
    assert not GaussianSplatScene(YX).gfx.node.material.depth_test
    assert GaussianSplatScene(ZYX).gfx.node.material.depth_test


def test_a_hidden_visual_loads_nothing_until_it_is_shown():
    scene = GaussianSplatScene(YX, appearance={"visible": False})
    assert not scene.gfx.node.draws_something
    scene.visual.appearance.visible = True
    scene.load(reslice=False)
    assert _light(scene) > 1


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_an_outline_is_refused():
    scene = GaussianSplatScene(YX)
    with pytest.raises(ValueError, match="cannot be outlined"):
        scene.controller.set_visual_outline(scene.visual.id, 1)
    assert scene.visual.outline.slot == 0


def test_too_many_clipping_planes_are_refused():
    scene = GaussianSplatScene(YX)
    planes = [
        clipping_plane(scene.store, (0.0, 0.0, 0.0, 1.0), float(i)) for i in range(15)
    ]
    with pytest.raises(Exception, match="at most 14"):
        scene.visual.clipping_planes = tuple(planes)


def test_a_coarsest_level_that_does_not_fit_is_refused():
    rng = np.random.default_rng(0)
    n = 60_000
    table = {
        "t": np.zeros(n, int),
        "z": rng.uniform(0, 400, n),
        "y": rng.uniform(0, 4e4, n),
        "x": rng.uniform(0, 4e4, n),
        "sz": np.full(n, 5.0),
        "sy": np.full(n, 5.0),
        "sx": np.full(n, 5.0),
        "channel": np.zeros(n, int),
        "photons": np.ones(n),
    }
    with pytest.raises(ValueError, match="backstop_max_slot_fraction"):
        GaussianSplatScene(
            YX,
            scenes.store(table),
            channels={0: _channel()},
            render_config=MultiscaleGaussianSplatRenderConfig(
                gpu_budget_bytes=12 * 4096 * 48
            ),
        )


def test_a_canvas_too_large_for_the_gpu_draws_nothing_and_says_so(monkeypatch):
    from cellier.render import _renderer, _splats

    scene = GaussianSplatScene(YX)
    assert scene.draw().any()
    monkeypatch.setattr(_renderer, "canvas_refusal", lambda *args: "Too large.")
    scene.view.invalidate_accumulation()
    with pytest.warns(RuntimeWarning, match="Nothing of it is drawn"):
        scene.draw()
    assert scene.view._renderer._splat_draws == []
    monkeypatch.undo()
    scene.draw()
    assert len(scene.view._renderer._splat_draws) == 1
    assert _splats.canvas_refusal((800, 600), 4) is None
    assert "take" in _splats.canvas_refusal((100_000, 100_000), 4)


def test_extra_sigma_needs_one_number_per_axis():
    with pytest.raises(ValueError, match="3 downsampled axes"):
        GaussianSplatScene(YX, appearance={"extra_sigma": (1.0, 2.0)})


def test_a_view_along_the_steps_draws_nothing_and_says_why():
    scene = GaussianSplatScene(("t", "x"))
    status = scene.controller._compute_draw_status(scene.visual)
    assert not status.drawable
    assert "sliced axis (t)" in status.reason


def test_the_model_round_trips():
    scene = GaussianSplatScene(
        ZYX,
        highlight=GaussianSplatHighlight(
            shape=GaussianSplatSphere(center=(0.0, 0.0, 0.0), radius=1.0), mode="keep"
        ),
    )
    again = MultiscaleGaussianSplatVisual.model_validate_json(
        scene.visual.model_dump_json()
    )
    assert again.channels == scene.visual.channels
    assert again.highlight == scene.visual.highlight
    assert again.render_config == scene.visual.render_config


# ---------------------------------------------------------------------------
# Picks
# ---------------------------------------------------------------------------


def _pixel_of(scene, point) -> tuple[float, float]:
    """Where a point of the data frame is on the canvas, logical pixels."""
    clip = scene.matrix @ np.append(point, 1.0)
    width, height = scene.view.widget.get_logical_size()
    return (
        (clip[0] / clip[3] + 1) / 2 * width,
        (1 - clip[1] / clip[3]) / 2 * height,
    )


@pytest.mark.parametrize("displayed", [ZYX, YX], ids=["3d", "2d"])
@pytest.mark.parametrize("level", [1, 3])
def test_a_pick_finds_the_row_under_the_pointer(displayed, level):
    scene = GaussianSplatScene(
        displayed, size=(320, 240), appearance={"force_level": level}
    )
    scene.draw()
    pool = scene.gfx.pool
    painting = scene.gfx.node.painting(camera_moving=False)
    instances = np.concatenate(
        [
            np.arange(first, first + count)
            for first, count in zip(painting.first, painting.count, strict=True)
        ]
    )
    hits = 0
    for instance in instances.tolist():
        row = pool.read_instances(instance, 1)[0]
        hit = scene.view.pick_splats(*_pixel_of(scene, row["position"]), None)
        assert hit is not None
        info = scene.gfx.pick_info(hit.instance, hit.mass_share, hit.n_rows)
        hits += hit.instance == instance
        assert info.level == level - 1
        rows = asyncio.run(scene.store.read_rows(0, info.first_row, info.row_count))
        assert info.weight == info.row_count
        assert (rows["channel"] == info.channel).all()
        mean = [rows[a].mean() for a in "zyx"]
        np.testing.assert_allclose(info.mean, mean, atol=1e-2)
        assert 0 < info.mass_share <= 1
    # Splats overlap; most of them still win at their own mean.
    assert hits > len(instances) / 2


def test_a_pick_beside_the_splats_finds_nothing():
    scene = GaussianSplatScene(YX, size=(320, 240))
    scene.draw()
    assert scene.view.pick_splats(1, 1, None) is None


def test_picks_follow_the_slab_and_the_clips():
    scene = GaussianSplatScene(YX, slab=("z", 60.0, 5.0), size=(320, 240))
    scene.draw()
    draw = scene.view._renderer._splat_draws[0]
    blender = scene.view._renderer._blender
    mass = 0.0
    for x, y in np.ndindex(32, 24):
        rows, total = rows_at(draw, blender, (10 * x, 10 * y))
        assert len(rows) == total
        mass += rows[:, 1].sum()
    light = scene.accumulation().sum(axis=0)[::10, ::10].sum()
    assert mass == pytest.approx(light, rel=1e-3)


def test_what_was_drawn_later_wins_a_pick():
    scene = GaussianSplatScene(YX, size=(320, 240))
    scene.draw()
    renderer = scene.view._renderer
    center = scene.gfx.node.bounds.mean(axis=0)
    clip = np.asarray(scene.view.camera.camera_matrix) @ np.append(center, 1.0)
    pixel = (int((clip[0] + 1) / 2 * 320), int((1 - clip[1]) / 2 * 240))
    order = renderer._splat_order[id(scene.gfx.node)]
    before, after, gizmo = object(), object(), object()
    renderer._splat_order |= {id(before): order - 1, id(after): order + 1}
    assert renderer.pick_splats(pixel, before) is not None
    assert renderer.pick_splats(pixel, after) is None
    assert renderer.pick_splats(pixel, gizmo) is None


def test_a_visual_that_is_not_pickable_is_not_found():
    scene = GaussianSplatScene(YX, size=(320, 240), pick_write=False)
    scene.draw()
    instance = int(scene.gfx.node.painting(camera_moving=False).first[0])
    row = scene.gfx.pool.read_instances(instance, 1)[0]
    at = _pixel_of(scene, row["position"])
    assert scene.view.pick_splats(*at, None) is None
    scene.visual.pick_write = True
    assert scene.view.pick_splats(*at, None) is not None


def test_a_press_reports_the_visual_and_emits_the_rows():
    import pygfx as gfx

    scene = GaussianSplatScene(YX, size=(320, 240))
    scene.draw()
    controller = scene.controller
    instance = int(scene.gfx.node.painting(camera_moving=False).first[0])
    row = scene.gfx.pool.read_instances(instance, 1)[0]
    x, y = _pixel_of(scene, row["position"])
    seen, presses = [], []
    owner = controller._id
    controller.on_mouse_press_2d(scene.canvas_id, presses.append, owner_id=owner)

    def press(kind):
        controller._render_manager._on_canvas_pointer_event(
            gfx.PointerEvent(
                kind,
                x=x,
                y=y,
                button=1,
                buttons=(1,),
                modifiers=(),
                pick_info={"world_object": None},
            ),
            scene.canvas_id,
        )

    press("pointer_down")
    assert presses[0].pick_info.hit_visual_id == scene.visual.id

    controller.on_pick(
        scene.canvas_id, GaussianSplatPickEvent, seen.append, owner_id=owner
    )

    async def go():
        press("pointer_down")
        assert not seen
        for _ in range(200):
            if seen:
                break
            await asyncio.sleep(0.01)

    asyncio.run(go())
    (event,) = seen
    info = event.pick_info
    assert event.visual_id == scene.visual.id
    assert event.action == "press"
    assert len(info.rows["photons"]) == info.row_count
    assert info.channel_name == ("a", "b")[info.channel]


# ---------------------------------------------------------------------------
# Contrast
# ---------------------------------------------------------------------------


def _blob(n=20_000):
    rng = np.random.default_rng(1)
    return {
        "t": np.zeros(n, int),
        "z": rng.normal(0, 20, n),
        "y": rng.normal(0, 100, n),
        "x": rng.normal(0, 100, n),
        "sz": np.full(n, 30.0),
        "sy": np.full(n, 30.0),
        "sx": np.full(n, 30.0),
        "channel": np.zeros(n, int),
        "photons": np.ones(n),
    }


@pytest.mark.parametrize("level", [0, 2])
def test_an_estimated_limit_is_the_density_of_a_known_blob(level):
    store = scenes.store(_blob())
    limits = estimate_contrast_limits(
        store, level=level, axis="z", pixel_size=10.0, percentile=100, transform=None
    )
    peak = 20_000 / (2 * np.pi * (100.0**2 + 30.0**2))
    assert limits[0][0] == 0.0
    assert limits[0][1] == pytest.approx(peak, rel=0.1)


def test_an_estimate_under_a_transform_is_what_the_visual_draws():
    # Seen along z, a pixel of the picture is as bright as the estimate says.
    data = scenes.store(_blob())
    matrix = np.diag((1.0, 4.0, 1.0, 1.0, 1.0))
    scene = GaussianSplatScene(
        YX, data, transform=matrix, channels={0: _channel()}, size=(200, 200)
    )
    limits = estimate_contrast_limits(
        data,
        level=0,
        axis="z",
        pixel_size=5.0,
        percentile=100,
        transform=scene.visual.transform,
    )
    scene.visual.channels[0].contrast_limits = limits[0]
    scene.visual.channels[0].color = "white"
    peak = scene.draw().max() / 255
    linear = ((peak + 0.055) / 1.055) ** 2.4
    assert linear == pytest.approx(1.0, abs=0.15)


# ---------------------------------------------------------------------------
# Contrast limits from what is drawn
# ---------------------------------------------------------------------------

_INSIDE = GaussianSplatSphere(center=(15.0, 20.0, 4000.0), radius=30.0)


@pytest.mark.parametrize("displayed", [YX, ZYX])
def test_limits_fitted_to_the_view_are_of_the_light_drawn(displayed):
    scene = GaussianSplatScene(displayed, appearance={"force_level": 1})
    scene.visual.highlight = GaussianSplatHighlight(
        shape=_INSIDE, color="white", contrast_limits=(0.0, 0.02)
    )
    scene.draw()
    scene.controller.fit_gaussian_splat_contrast(scene.visual.id, percentile=100)
    # Everything that was lit is now within its limits, and the brightest
    # pixel of each slot is at them.
    scene.draw()
    light = scene.accumulation()
    draw = scene.view._renderer._splat_draws[0]
    channels = [*scene.visual.channels.values(), scene.visual.highlight]
    linear = np.diag(scenes.SCALE[1:])
    world_per_data = np.linalg.det(linear) ** (1 / 3)
    for slot, channel in enumerate(channels):
        low, high = channel.contrast_limits
        peak = light[slot].max() / draw.pixel_area * world_per_data**2
        assert low == 0.0
        assert high == pytest.approx(peak, rel=1e-6)


def test_a_percentile_is_of_the_lit_pixels():
    scene = GaussianSplatScene(YX, channels={0: _channel()})
    scene.draw()
    light = scene.accumulation()[0]
    full = scene.controller.fit_gaussian_splat_contrast(scene.visual.id, percentile=100)
    half = scene.controller.fit_gaussian_splat_contrast(scene.visual.id, percentile=50)
    expected = np.median(light[light > 0]) / light.max()
    assert half[0][1] / full[0][1] == pytest.approx(expected, rel=1e-6)
    assert scene.visual.channels[0].contrast_limits == half[0]


def test_hidden_channels_and_what_lights_nothing_keep_their_limits():
    scene = GaussianSplatScene(
        YX,
        channels={0: _channel(), 1: _channel(visible=False)},
        clip=((0.0, 0.0, 0.0, 1.0), 1e6),
    )
    scene.draw()
    assert scene.controller.fit_gaussian_splat_contrast(scene.visual.id) == {}
    scene.visual.clipping_planes = ()
    scene.draw()
    assert set(scene.controller.fit_gaussian_splat_contrast(scene.visual.id)) == {0}
    assert scene.visual.channels[1].contrast_limits == (0.0, 0.01)


def test_several_visuals_get_the_same_limits():
    one = GaussianSplatScene(YX, channels={0: _channel()})
    other = one.controller.add_gaussian_splat_multiscale(
        one.store, one.scene_id, {0: _channel()}, transform=one.visual.transform
    )
    one.controller.add_canvas(scene_id=one.scene_id, canvas_size=(64, 48))
    one.load()
    views = [
        one.controller.get_canvas_view(i)
        for i in one.controller.get_canvas_ids(one.scene_id)
    ]
    views[1].camera.width = views[1].camera.height = 100.0
    for view in views:
        view.widget.draw()
    limits = one.controller.fit_gaussian_splat_contrast(
        [one.visual.id, other.id], percentile=100
    )
    peaks = [
        v.splat_densities(g.node).max()
        for v in views
        for g in (
            one.gfx,
            one.controller._render_manager._scenes[one.scene_id].get_visual(other.id),
        )
    ]
    assert limits[0][1] == pytest.approx(one.gfx.data_density(max(peaks)))
    assert one.visual.channels[0].contrast_limits == limits[0]
    assert other.channels[0].contrast_limits == limits[0]


def test_a_fit_by_event_is_heard_by_who_asked():
    from uuid import uuid4

    scene = GaussianSplatScene(YX, channels={0: _channel()})
    scene.draw()
    heard = []
    me = uuid4()
    scene.controller._outgoing_events.subscribe(
        ChannelAppearanceChangedEvent,
        heard.append,
        entity_id=scene.visual.id,
        owner_id=me,
    )
    scene.controller.incoming_events.emit(
        GaussianSplatContrastFitUpdateEvent(me, (scene.visual.id,), 99.0)
    )
    assert [e.field_name for e in heard] == ["contrast_limits"]
    assert heard[0].source_id != me
    highlight = GaussianSplatHighlight(shape=_INSIDE, mode="keep")
    scene.controller.incoming_events.emit(
        GaussianSplatHighlightUpdateEvent(me, scene.visual.id, highlight)
    )
    assert scene.visual.highlight == highlight


@pytest.mark.parametrize("percentile", [0, 101])
def test_a_bad_percentile_is_refused(percentile):
    scene = GaussianSplatScene(YX)
    with pytest.raises(ValueError, match="percentile"):
        scene.controller.fit_gaussian_splat_contrast(
            scene.visual.id, percentile=percentile
        )


def test_an_estimate_works_inside_a_running_loop():
    store = scenes.store(_blob())

    async def go():
        return estimate_contrast_limits(
            store, level=1, axis="x", pixel_size=10.0, percentile=99, transform=None
        )

    assert asyncio.run(go())[0][1] > 0


@pytest.mark.parametrize(
    "bad", [{"axis": None}, {"axis": "t"}, {"pixel_size": 0.0}, {"percentile": 0.0}]
)
def test_a_bad_estimate_is_refused(bad):
    arguments = {"level": 0, "axis": "z", "pixel_size": 10.0, "percentile": 99.0}
    with pytest.raises(ValueError):
        estimate_contrast_limits(
            scenes.store(_blob(500)), **(arguments | bad), transform=None
        )


# ---------------------------------------------------------------------------
# Data of two axes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("displayed", [YX, ZYX], ids=["2d", "3d"])
def test_two_downsampled_axes(displayed):
    rng = np.random.default_rng(2)
    n = 400
    source = {
        "y": rng.normal(0, 50, n),
        "x": rng.normal(0, 50, n),
        "sy": np.full(n, 3.0),
        "sx": np.full(n, 3.0),
    }
    data = build_levels(
        source, None, axes=scenes.axes()[2:], channel=None, block_size=16
    )
    # A sheet across t and z, at z = 5.
    matrix = np.zeros((5, 3))
    matrix[2, 0] = matrix[3, 1] = matrix[4, 2] = 1.0
    matrix[1, 2] = 5.0
    scene = GaussianSplatScene(
        displayed,
        data,
        transform=matrix,
        channels={0: _channel()},
        size=(64, 64),
    )
    if displayed == YX:
        # The slice at z = 0 does not hold the sheet.
        scene.draw()
        assert not scene.gfx.node.draws_something
        scene.controller.update_slice_indices(scene.scene_id, {1: 5.0})
        scene.load(reslice=False)
        assert _light(scene) == pytest.approx(n, rel=0.02)
    else:
        assert _light(scene) > 0.5 * n
    instance = int(scene.gfx.node.painting(camera_moving=False).first[0])
    row = scene.gfx.pool.read_instances(instance, 1)[0]
    hit = scene.view.pick_splats(*_pixel_of(scene, row["position"]), None)
    info = scene.gfx.pick_info(hit.instance, hit.mass_share, hit.n_rows)
    assert len(info.mean) == 2
