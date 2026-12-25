"""Loading localizations: the plan, the pages and what is painted from them."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from cellier.data import build_levels
from cellier.data.gaussian_splat._grid import PAGE_ROWS
from cellier.data.gaussian_splat._requests import GaussianSplatPageRequest
from cellier.render.scheduling import ChunkClass
from cellier.render.scheduling._types import ChunkState
from cellier.render.visuals._chunked import fit_classes
from cellier.render.visuals._gaussian_splat_index import (
    GaussianSplatIndex,
    boxes_meet_planes,
)
from cellier.render.visuals._gaussian_splat_plan import (
    GaussianSplatPlanner,
    GaussianSplatView,
)
from cellier.render.visuals._gaussian_splat_pool import PAGE_BYTES, join_runs
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    MultiscaleGaussianSplatRenderConfig,
    ProgressiveLoadingConfig,
)
from tests.render import _gaussian_splat_scene as scenes
from tests.render._gaussian_splat_scene import GaussianSplatScene

ZYX, YX = ("z", "y", "x"), ("y", "x")

LOADING = ProgressiveLoadingConfig(
    backstop_level=3, intermediate_offsets=(1,), intermediate_max_slot_fraction=0.2
)


def _source(n=120_000, seed=0):
    """Clusters over a sheet, two channels, two steps."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform([0, -2000, -2000], [400, 2000, 2000], (150, 3))
    p = centres[rng.integers(0, 150, n)] + rng.normal(0, 60, (n, 3))
    p[: n // 4] = rng.uniform([0, -2000, -2000], [400, 2000, 2000], (n // 4, 3))
    return {
        "t": rng.integers(0, 2, n),
        "z": p[:, 0],
        "y": p[:, 1],
        "x": p[:, 2],
        "sz": rng.uniform(5, 20, n),
        "sy": rng.uniform(5, 20, n),
        "sx": rng.uniform(5, 20, n),
        "channel": rng.integers(0, 2, n),
        "photons": rng.uniform(100, 1000, n),
    }


def _build(source, cell=32.0):
    axes = tuple(
        axis.model_copy(update={"first_cell": cell})
        if hasattr(axis, "first_cell")
        else axis
        for axis in scenes.axes()
    )
    return build_levels(
        source,
        None,
        axes=axes,
        channel=scenes.ChannelColumn("channel", names=("a", "b")),
        attributes=("photons",),
        block_size=16,
    )


@pytest.fixture(scope="module")
def data():
    return _build(_source())


@pytest.fixture(scope="module")
def index(data):
    return GaussianSplatIndex(data)


@pytest.fixture(scope="module")
def planner(data, index):
    return GaussianSplatPlanner(index, data.grid)


def _rows_per_cell(store, index):
    """Per level, the rows of every cell, read from the store."""
    out = []
    for level in range(index.n_levels):
        rows = np.zeros(index.n_cells, np.int64)
        for brick, pages in enumerate(index.pages[level].tolist()):
            for page in range(pages):
                request = GaussianSplatPageRequest(None, None, level, brick, page)
                got = asyncio.run(store.get_data(request))
                cells = index.find_cells(
                    int(index.series[level][brick]), got.base_cells
                )
                starts = np.append(got.base_starts, got.n_rows)
                rows[cells] += np.diff(starts)
        out.append(rows)
    return out


@pytest.fixture(scope="module")
def rows_per_cell(data, index):
    return _rows_per_cell(data, index)


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------


def test_every_level_holds_every_cell_once(index, rows_per_cell):
    for level in range(index.n_levels):
        assert (index.owner[level] >= 0).all()
        assert (rows_per_cell[level] > 0).all()
        total = np.bincount(index.owner[level], weights=rows_per_cell[level])
        assert np.array_equal(total, index.counts[level])
        assert index.estimate[level].sum() == pytest.approx(index.counts[level].sum())


def test_page_keys_unpack(index):
    for level in range(index.n_levels):
        bricks = np.arange(len(index.counts[level]))[::-1]
        keys = index.page_keys(level, bricks)
        assert len(np.unique(keys)) == len(keys) == index.pages[level].sum()
        levels, found, page = index.unpack(keys)
        assert (levels == level).all()
        assert np.array_equal(np.unique(found), np.sort(bricks))
        assert (page < index.pages[level][found]).all()


def test_an_unknown_brick_is_an_error(index):
    with pytest.raises(KeyError):
        index.find_bricks(0, np.array([0]), np.array([[4000, 0, 0]]))


def test_paint_takes_the_target_over_the_coarse_ones(index):
    coarse, target = index.empty_masks(), index.empty_masks()
    assert (index.paint(coarse) == -1).all()
    coarse[2][:] = True
    coarse[1][3] = True
    target[3][:2] = True
    painted = index.paint(coarse, target)
    assert (painted[index.owner[3] < 2] == 3).all()
    rest = index.owner[3] >= 2
    assert (painted[rest & (index.owner[1] == 3)] == 1).all()
    assert (painted[rest & (index.owner[1] != 3)] == 2).all()


# ---------------------------------------------------------------------------
# Small parts
# ---------------------------------------------------------------------------


def test_boxes_and_planes():
    middle = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    half = np.array([1.0, 1.0, 1.0])
    plane = np.array([[1.0, 0.0, 0.0, -2.0]])
    assert boxes_meet_planes(middle, half, plane).tolist() == [False, True]
    each = np.array([[2.5, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert boxes_meet_planes(middle, each, plane).tolist() == [True, True]
    assert boxes_meet_planes(middle, half, np.zeros((0, 4))).all()


def test_runs_are_joined():
    first = np.array([0, 10, 40, 45])
    count = np.array([10, 5, 5, 1])
    assert join_runs(first, count) == [(0, 15), (40, 6)]
    assert join_runs(first[:0], count[:0]) == []


def test_fit_classes_by_size():
    sizes = {1: 3, 2: 2, 3: 4, 4: 1, 5: 2, 6: 1}
    size_of = lambda ids: np.array([sizes[i] for i in ids.tolist()], np.int64)  # noqa: E731
    fitted = fit_classes(
        np.array([1, 2, 3]),
        [(1, np.array([2, 4, 5]))],
        np.array([4, 5, 6, 3]),
        always=np.array([1]),
        budget=10,
        backstop_cap=3,
        stage_cap=2,
        size_of=size_of,
    )
    assert fitted.always.tolist() == [1]  # 3 slots, outside the cap
    assert fitted.backstop.tolist() == [2]  # 2 of 3; 3 does not fit
    assert fitted.stages == [(1, pytest.approx([4]))]  # 1 of 2; 5 does not fit
    assert fitted.target.tolist() == [5, 6]  # 4 taken; 3 does not fit
    assert fitted.target_overlap.tolist() == [4]
    assert fitted.n_truncated_backstop == 4
    assert fitted.n_truncated_stages == 2
    assert fitted.n_truncated_target == 4


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _view(index, *, eye=(0.0, 0.0, 3000.0), focal=400.0, world_per_px=1.0, planes=None):
    # Pygfx order: x, y, z from data z, y, x.
    matrix = np.zeros((4, 4))
    matrix[0, 2] = matrix[1, 1] = matrix[2, 0] = matrix[3, 3] = 1.0
    return GaussianSplatView(
        rendered_from_data=matrix,
        planes=planes,
        clips=np.zeros((0, 4)),
        eye=np.array(eye),
        focal_px=focal,
        world_per_px=world_per_px,
    )


def _plan(planner, view, **kwargs):
    index = planner.index
    shown = np.zeros(index.n_channels * index.n_steps, bool)
    shown[::2] = True  # step 0 of both channels
    defaults = {
        "loading": LOADING,
        "pool_pages": 100_000,
        "budget_pages": 100_000,
        "max_rows": 10_000_000,
        "bias": 1.0,
        "force_level": None,
    }
    return planner.plan(view, shown, **(defaults | kwargs))


def _levels_of(masks):
    return [level for level, mask in enumerate(masks) if mask.any()]


def test_near_is_finer_than_far(planner, index):
    # Level 1's cell of 32 is over 2 px nearer than 6400.
    plan = _plan(planner, _view(index, eye=(0.0, 0.0, 2500.0)))
    distance = planner._distance(plan.view, 0, np.arange(index.n_cells))
    painted = index.paint(plan.coarse, plan.target)
    shown = plan.shown[index.cell_series]
    assert (painted[shown] >= 0).all()
    assert (painted[~shown] == -1).all()
    assert painted[shown & (distance < 3000)].max() <= 1
    # Far enough out, everything is coarse.
    far = _plan(planner, _view(index, eye=(0.0, 0.0, 50_000.0)))
    assert _levels_of(far.target)[0] >= 3


def test_bias_over_one_is_coarser(planner, index):
    view = _view(index, eye=(0.0, 0.0, 4000.0))

    def rows(bias):
        plan = _plan(planner, view, bias=bias)
        return index.rows(index.paint(plan.coarse, plan.target))

    assert rows(4.0) < rows(1.0) <= rows(0.25)


def test_a_parallel_view_draws_one_level(planner, index):
    for world_per_px, expected in ((1.0, 0), (24.0, 1), (48.0, 2), (1e4, 4)):
        view = _view(index, focal=None, world_per_px=world_per_px)
        assert _levels_of(_plan(planner, view).target) == [
            min(expected, index.n_levels - 1)
        ]


def test_a_parallel_view_over_max_rows_is_coarser_everywhere(planner, index):
    view = _view(index, focal=None, world_per_px=1.0)
    fine = _plan(planner, view)
    rows = index.rows(index.paint(fine.coarse, fine.target))
    plan = _plan(planner, view, max_rows=int(rows * 0.9))
    (level,) = _levels_of(plan.target)
    assert level >= 1
    assert plan.n_truncated_target == 0
    painted = index.paint(plan.coarse, plan.target)
    assert index.rows(painted, plan.seen) <= rows * 0.9


def test_a_parallel_view_over_the_pool_is_coarser_everywhere(planner, index):
    view = _view(index, focal=None, world_per_px=1.0)
    n = len(_plan(planner, view).keys)
    plan = _plan(planner, view, pool_pages=n // 2, budget_pages=n // 2)
    assert plan.n_truncated_target == 0
    assert len(_levels_of(plan.target)) == 1
    assert len(plan.keys) <= n // 2


def test_perspective_over_max_rows_keeps_the_nearest(planner, index):
    view = _view(index, eye=(0.0, 0.0, 3000.0))
    whole = _plan(planner, view)
    rows = index.rows(index.paint(whole.coarse, whole.target))
    plan = _plan(planner, view, max_rows=int(0.9 * rows))
    painted = index.paint(plan.coarse, plan.target)
    assert index.rows(painted, plan.seen) <= 0.9 * rows
    assert plan.n_truncated_target > 0 and not plan.target_cut_by_pool
    # What was kept of each level is nearer than what was cut.
    kept = np.concatenate(
        [
            planner._distance(view, k, np.flatnonzero(plan.target[k] & whole.target[k]))
            for k in range(index.n_levels)
        ]
    )
    cut = np.concatenate(
        [
            planner._distance(
                view, k, np.flatnonzero(whole.target[k] & ~plan.target[k])
            )
            for k in range(index.n_levels)
        ]
    )
    assert kept.max() <= cut.min() + 1e-6


def test_the_coarsest_level_is_never_cut(planner, index):
    plan = _plan(planner, _view(index), max_rows=1)
    painted = index.paint(plan.coarse, plan.target)
    assert (painted[plan.shown[index.cell_series]] >= 0).all()


def test_the_pool_cuts_the_target_and_says_so(planner, index):
    view = _view(index, eye=(0.0, 0.0, 1500.0))
    n = len(_plan(planner, view).keys)
    plan = _plan(planner, view, pool_pages=n // 2, budget_pages=n // 2)
    assert plan.target_cut_by_pool
    assert len(plan.keys) <= n // 2


def test_keys_are_in_class_order_and_once(planner, index):
    plan = _plan(planner, _view(index, eye=(0.0, 0.0, 2000.0)))
    assert len(np.unique(plan.keys)) == len(plan.keys)
    rank = {int(ChunkClass.BACKSTOP): 0, 1: 1, int(ChunkClass.TARGET): 2}
    order = [rank[int(c)] for c in plan.cls]
    assert order == sorted(order)
    level, _, _ = index.unpack(plan.keys[:1])
    assert level[0] == index.n_levels - 1


def test_backstop_only_plans_the_coarse_levels(planner, index):
    plan = _plan(planner, _view(index), backstop_only=True)
    assert set(plan.cls.tolist()) == {int(ChunkClass.BACKSTOP)}
    assert not _levels_of(plan.target)


def test_what_is_outside_the_view_is_not_the_target(planner, index):
    planes = np.array([[0.0, 0.0, 1.0, 0.0]])  # data x over the centre
    plan = _plan(planner, _view(index, planes=planes, focal=None))
    (level,) = _levels_of(plan.target)
    middles = planner.middles[level][plan.target[level]]
    assert middles[:, 2].min() >= -planner.halves[level][2]


@pytest.mark.parametrize("force", [1, 2, 99])
def test_force_level(planner, index, force):
    plan = _plan(planner, _view(index, eye=(0.0, 0.0, 9e4)), force_level=force)
    painted = index.paint(plan.coarse, plan.target)
    shown = plan.shown[index.cell_series]
    assert set(painted[shown].tolist()) == {min(force, index.n_levels) - 1}


def test_force_level_is_not_made_coarser_by_max_rows(planner, index):
    for focal in (400.0, None):
        view = _view(index, focal=focal)
        plan = _plan(planner, view, force_level=1, max_rows=1)
        painted = index.paint(plan.coarse, plan.target)
        assert set(painted[plan.shown[index.cell_series]].tolist()) == {0}
        assert plan.n_truncated_target == 0


def test_force_level_is_still_cut_by_the_pool(planner, index):
    n = len(_plan(planner, _view(index), force_level=1).keys)
    pages = {"pool_pages": n // 2, "budget_pages": n // 2}
    plan = _plan(planner, _view(index), force_level=1, max_rows=1, **pages)
    assert plan.target_cut_by_pool
    assert len(plan.keys) <= n // 2


# ---------------------------------------------------------------------------
# While loading
# ---------------------------------------------------------------------------


def _channels():
    return {
        i: GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.1), color=color)
        for i, color in enumerate(("#ff0000", "#00ff00"))
    }


@pytest.fixture
def checked(data, rows_per_cell, offscreen_renderer, monkeypatch):
    """A scene whose every painting is checked."""
    from cellier.render.visuals import _gaussian_splat_pool as module

    seen = []
    paint = module.GaussianSplatPool.paint

    def check(self):
        paint(self)
        for moving in (False, True):
            painting = self.node._paintings[moving]
            drawn = np.zeros(self.index.n_cells, np.int64)
            np.add.at(drawn, painting.cell, painting.count)
            level = np.full(self.index.n_cells, -1)
            level[painting.cell] = painting.level
            for k in range(self.index.n_levels):
                mine = level == k
                # A cell is drawn by one level, whole.
                assert np.array_equal(drawn[mine], rows_per_cell[k][mine])
                assert (painting.level[mine[painting.cell]] == k).all()
            if self.plan is not None:
                shown = self.plan.shown[self.index.cell_series]
                assert (level[~shown] == -1).all()
                last = self.index.n_levels - 1
                there = self.present[last] & self.plan.shown[self.index.series[last]]
                wanted = self.plan.shown[self.index.series[last]]
                if np.array_equal(there, wanted):
                    assert (level[shown] >= 0).all()
        seen.append(dict(self.stats))

    monkeypatch.setattr(module.GaussianSplatPool, "paint", check)

    def make(displayed=ZYX, budget=None, **config):
        config = {"loading": LOADING} | config
        if budget is not None:
            config["gpu_budget_bytes"] = budget * PAGE_BYTES
        scene = GaussianSplatScene(
            displayed,
            data,
            size=(200, 150),
            transform=np.eye(5),
            channels=_channels(),
            render_config=MultiscaleGaussianSplatRenderConfig(**config),
        )
        scene.paintings = seen
        return scene

    return make


def test_no_cell_is_drawn_twice_or_left_out_while_loading(checked):
    scene = checked()
    camera = scene.view.camera
    for width in (2500.0, 700.0, 200.0, 5000.0):
        camera.width = camera.height = width
        scene.load()
    for axis, step in ((0, 1.0), (0, 0.0)):
        scene.controller.update_slice_indices(scene.scene_id, {axis: step})
        scene.load(reslice=False)
    assert len(scene.paintings) > 8
    assert scene.gfx.pool.complete


def test_nor_in_a_small_pool(checked):
    with pytest.warns(RuntimeWarning, match="the far part is drawn coarser"):
        scene = checked(budget=120)
        camera = scene.view.camera
        for width in (700.0, 200.0, 5000.0, 400.0):
            camera.width = camera.height = width
            scene.load()
    assert scene.gfx.pool.n_slots == 120
    assert scene.gfx.pool.complete


def test_2d_views_too(checked):
    scene = checked(YX)
    camera = scene.view.camera
    for width in (4000.0, 500.0, 60.0):
        camera.width, camera.height = width, width * 0.75
        scene.load()
        painting = scene.gfx.node.painting(camera_moving=False)
        in_view = boxes_meet_planes(
            painting.middle,
            painting.half,
            scene.gfx.pool.plan.view.planes,
        )
        assert len(set(painting.level[in_view].tolist())) == 1


def test_the_light_does_not_depend_on_the_level(checked):
    scene = checked()
    light = []
    for level in (1, 2, 4, None):
        scene.visual.appearance.force_level = level
        scene.load()
        scene.draw()
        light.append(scene.accumulation().sum())
    np.testing.assert_allclose(light, light[0], rtol=0.02)


def test_a_drag_of_the_steps_loads_the_coarse_levels(checked):
    scene = checked()
    plans = []
    set_plan = scene.gfx.pool.set_plan
    scene.gfx.pool.set_plan = lambda plan: (plans.append(plan), set_plan(plan))

    async def drag():
        with scene.controller.dims_interaction(scene.scene_id):
            scene.controller.update_slice_indices(scene.scene_id, {0: 1.0})
            # A second tick at the same step loads no more.
            scene.controller.update_slice_indices(scene.scene_id, {0: 1.1})

    asyncio.run(drag())
    assert [plan.backstop_only for plan in plans] == [True, True, False]
    assert set(plans[0].cls.tolist()) == {int(ChunkClass.BACKSTOP)}
    assert int(ChunkClass.TARGET) in set(plans[-1].cls.tolist())


def test_a_drag_of_a_projected_axis_keeps_the_target(checked):
    scene = checked(YX)
    scene.visual.appearance.coarsest_while_moving_2d = True
    scene.load()
    keys = scene.gfx.pool.plan.keys
    with scene.controller.dims_interaction(scene.scene_id):
        scene.controller.update_slice_indices(scene.scene_id, {1: 50.0})
        assert np.array_equal(scene.gfx.pool.plan.keys, keys)


def test_max_rows_applies_at_once(checked):
    scene = checked()
    scene.load()
    before = scene.gfx.pool.stats["rows"]
    scene.visual.render_config = scene.visual.render_config.model_copy(
        update={"max_rows": before // 2}
    )
    scene.load(reslice=False)
    assert scene.gfx.pool.stats["rows"] < before


def test_coarse_motion_draws_without_the_target(checked):
    scene = checked()
    scene.view.camera.width = scene.view.camera.height = 900.0
    scene.load()
    node = scene.gfx.node
    matrix = node.clip_from_data(scene.view.camera)
    for mode, fewer in (("full", False), ("half_resolution", False), ("coarse", True)):
        scene.visual.appearance.camera_motion = mode
        still, moving = (
            sum(n for _, n in node.runs_in_view(matrix, camera_moving=flag))
            for flag in (False, True)
        )
        assert (moving < still) is fewer


# ---------------------------------------------------------------------------
# Bricks of several pages
# ---------------------------------------------------------------------------


def test_a_brick_draws_once_all_its_pages_are_here(offscreen_renderer):
    n = 3 * PAGE_ROWS
    rng = np.random.default_rng(4)
    source = _source(n) | {
        "t": np.zeros(n, int),
        "channel": np.zeros(n, int),
        # In one brick of level 0, off its edges.
        "z": rng.uniform(150, 160, n),
        "y": rng.uniform(150, 160, n),
        "x": rng.uniform(150, 160, n),
    }
    source["x"][0] = source["y"][0] = source["z"][0] = -400.0
    scene = GaussianSplatScene(
        ZYX,
        _build(source),
        transform=np.eye(5),
        channels={0: _channels()[0]},
        appearance={"force_level": 1},
    )
    pool = scene.gfx.pool
    assert pool.index.pages[0].max() > 1
    painting = scene.gfx.node.painting(camera_moving=False)
    assert painting.count.sum() == n

    slot = np.flatnonzero(pool.slot_key >= 0)
    key = pool.slot_key[slot]
    level, _, page = pool.index.unpack(key)
    state = np.full(len(key), int(ChunkState.RESIDENT))
    state[(level == 0) & (page == 1)] = int(ChunkState.QUEUED)
    pool.rebuild_draw(SimpleNamespace(key=key, slot=slot, state=state, complete=False))
    painting = scene.gfx.node.painting(camera_moving=False)
    several = np.flatnonzero(pool.index.pages[0] > 1)
    missing = np.isin(pool.index.owner[0], several)
    assert (painting.level[missing[painting.cell]] > 0).all()
    # What is drawn instead holds the same localizations.
    rows = [
        pool.read_instances(int(f), int(c))["weight"].sum()
        for f, c in zip(painting.first, painting.count, strict=True)
    ]
    assert sum(rows) == pytest.approx(n)
