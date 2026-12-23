"""The contract of the two Gaussian splat stores, and of the builder that makes them.

The same input gives the same bricks, pages and rows from memory and from disk.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cellier.data import (
    DataStoreType,
    GaussianSplatPageRequest,
    GaussianSplatParquetStore,
    MultiscaleGaussianSplatMemoryStore,
    build_levels,
    estimate_levels,
)
from cellier.data.gaussian_splat import _build, _grid
from cellier.data.gaussian_splat._grid import PAGE_ROWS
from tests.data._gaussian_splat import declaration, space, steps, table

REFERENCE = Path(__file__).with_name("gaussian_splat_levels.json")


def _page(store, level, brick, page=0):
    request = GaussianSplatPageRequest(None, None, level, brick, page)
    return asyncio.run(store.get_data(request))


def _build_store(kind, tmp_path, source, **kwargs):
    out = None if kind == "memory" else tmp_path / "levels"
    return build_levels(source, out, **declaration(**kwargs))


@pytest.fixture(params=["memory", "parquet"])
def kind(request):
    return request.param


@pytest.fixture
def store(kind, tmp_path):
    return _build_store(kind, tmp_path, table())


@pytest.fixture
def both(tmp_path):
    source = table()
    return [_build_store(k, tmp_path, source) for k in ("memory", "parquet")]


# ---------------------------------------------------------------------------
# One answer from either store
# ---------------------------------------------------------------------------


def test_memory_and_disk_have_the_same_bricks(both):
    memory, parquet = both
    assert memory.level_count == parquet.level_count == 8
    assert memory.grid == parquet.grid
    assert memory.axis_extents == parquet.axis_extents
    for level in range(8):
        assert memory.level_info(level) == parquet.level_info(level)
        for a, b in zip(memory.bricks(level), parquet.bricks(level), strict=True):
            np.testing.assert_array_equal(a, b)


def test_memory_and_disk_give_the_same_pages(both):
    for level in range(8):
        for brick in range(len(both[0].bricks(level).counts)):
            a, b = (_page(s, level, brick) for s in both)
            for field in (
                "positions",
                "weight",
                "covariance",
                "base_cells",
                "base_starts",
            ):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_memory_and_disk_give_the_same_rows(both):
    for level, first, count in ((0, 0, 10), (0, 3000, 1500), (2, 5, 100)):
        a, b = (asyncio.run(s.read_rows(level, first, count)) for s in both)
        assert list(a) == list(b)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("bucket_rows", [100, 1000, 10_000])
def test_the_number_of_buckets_changes_nothing(tmp_path, bucket_rows):
    source, kwargs = table(), declaration()
    build_levels(source, tmp_path / "one", **kwargs)
    build_levels(source, tmp_path / "many", bucket_rows=bucket_rows, **kwargs)
    files = sorted((tmp_path / "one").iterdir())
    assert len(files) == 8
    for path in files:
        a, b = pq.ParquetFile(path), pq.ParquetFile(tmp_path / "many" / path.name)
        assert a.num_row_groups == b.num_row_groups
        assert a.read().equals(b.read())
        assert a.metadata.metadata[b"cellier"] == b.metadata.metadata[b"cellier"]
    assert not (tmp_path / "many" / "buckets").exists()


# ---------------------------------------------------------------------------
# What the levels hold
# ---------------------------------------------------------------------------


def test_the_levels_match_the_stored_ones():
    """Levels 1, 4 and 7, merged by the prototype straight from the rows."""
    data = json.loads(REFERENCE.read_text())
    position = np.array(data["positions_xyz"])
    sigma = np.array(data["sigma_xyz"])
    source = {a: position[:, k] for k, a in enumerate("xyz")}
    source |= {f"sigma_{a}": sigma[:, k] for k, a in enumerate("xyz")}
    source["channel"] = np.array(data["channel"])
    store = build_levels(
        source,
        None,
        **declaration(axes=(space("x"), space("y"), space("z")), attributes=()),
    )
    for expected in data["levels"]:
        columns = store.levels[expected["level"]].columns
        mean = np.column_stack([columns[a] for a in "xyz"])
        want = np.array(expected["mean_xyz"])
        weight = np.array(expected["weight"])
        # The two sort a brick's cells differently.
        a = np.lexsort(np.round(mean, 4).T)
        b = np.lexsort(np.round(want, 4).T)
        np.testing.assert_allclose(mean[a], want[b], atol=1e-6)
        np.testing.assert_array_equal(columns["weight"][a], weight[b])
        np.testing.assert_array_equal(
            columns["channel"][a], np.array(expected["channel"])[b]
        )
        cov = np.column_stack(
            [columns[f"cov_{p}"] for p in ("xx", "xy", "xz", "yy", "yz", "zz")]
        )
        np.testing.assert_allclose(
            cov[a], np.array(expected["cov_xx_xy_xz_yy_yz_zz"])[b], rtol=1e-4, atol=1e-2
        )


def test_every_level_counts_every_localization_once(store):
    for level in range(1, store.level_count):
        n = store.level_info(level).rows
        rows = asyncio.run(store.read_rows(level, 0, n))
        assert rows["weight"].sum() == store.n_localizations
        ends = rows["first_row"] + rows["row_count"]
        np.testing.assert_array_equal(rows["first_row"][1:], ends[:-1])
        assert rows["first_row"][0] == 0
        assert ends[-1] == store.n_localizations


def test_a_merged_row_is_the_run_it_names(store):
    """The mean of the level 0 rows it counts, within its channel and step."""
    level = 4
    n = store.level_info(level).rows
    merged = asyncio.run(store.read_rows(level, 0, n))
    rows = asyncio.run(store.read_rows(0, 0, store.n_localizations))
    for k in np.random.default_rng(0).integers(0, n, 50):
        a = int(merged["first_row"][k])
        part = slice(a, a + int(merged["row_count"][k]))
        for axis in "xyz":
            assert rows[axis][part].mean() == pytest.approx(merged[axis][k], abs=1e-6)
        for key in ("channel", "round"):
            assert (rows[key][part] == merged[key][k]).all()


def test_attributes_stay_with_their_rows(store):
    source = table()
    rows = asyncio.run(store.read_rows(0, 0, store.n_localizations))
    for column in ("photons", "sigma_z"):
        a = np.lexsort((source["x"], source["y"]))
        b = np.lexsort((rows["x"], rows["y"]))
        np.testing.assert_array_equal(source[column][a], rows[column][b])


def test_pages_cover_a_brick_and_carry_its_base_cells(tmp_path, kind):
    rng = np.random.default_rng(1)
    n = 40_000
    source = {
        "x": rng.uniform(0, 4096, n),
        "y": rng.uniform(0, 4096, n),
        "sigma_x": np.full(n, 5.0),
        "sigma_y": np.full(n, 5.0),
    }
    store = _build_store(
        kind,
        tmp_path,
        source,
        axes=(space("y"), space("x")),
        channel=None,
        attributes=(),
    )
    table_1 = store.bricks(1)
    assert table_1.counts.tolist() == [store.level_info(1).rows]
    n_pages = -(-int(table_1.counts[0]) // PAGE_ROWS)
    assert n_pages > 2
    pages = [_page(store, 1, 0, p) for p in range(n_pages)]
    sizes = [p.n_rows for p in pages]
    assert sizes[0] == PAGE_ROWS
    assert sum(sizes) == table_1.counts[0]
    # Level 1 has two base cells a brick along an axis.
    cells = np.concatenate(
        [
            np.repeat(p.base_cells, np.diff([*p.base_starts, p.n_rows]), axis=0)
            for p in pages
        ]
    )
    positions = np.concatenate([p.positions for p in pages]) + store.grid.centre
    np.testing.assert_array_equal(cells, np.floor(positions / 2048.0))
    assert sorted({tuple(c) for c in cells.tolist()}) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert pages[0].covariance.shape == (PAGE_ROWS, 3)


def test_a_bricks_largest_variance_bounds_its_rows(store):
    for level in (0, 3):
        bricks = store.bricks(level)
        diagonal = [0, 3, 5]
        for brick in range(0, len(bricks.counts), 7):
            page = _page(store, level, brick)
            np.testing.assert_allclose(
                page.covariance[:, diagonal].max(0), bricks.max_var[brick], rtol=1e-6
            )


# ---------------------------------------------------------------------------
# Axes, steps and types
# ---------------------------------------------------------------------------


def test_the_store_describes_its_axes(store):
    system = store.data_coordinate_system
    assert [a.name for a in system.axes] == ["round", "z", "y", "x"]
    assert store.sliced_axes == (0,)
    assert store.downsampled_axes == (1, 2, 3)
    assert store.channel_names == ("a", "b")
    low, high = store.axis_extents[0]
    assert (low, high) == (-0.5, 2.5)
    source = table()
    assert store.axis_extents[3] == (source["x"].min(), source["x"].max())


def test_windows_are_half_open(tmp_path, kind):
    source = {
        "x": np.arange(6.0),
        "y": np.zeros(6),
        "frame": [0, 4, 5, 9, 10, 11],
    }
    axes = (
        steps("window", column="frame", values=None, edges=(0, 5, 10, 12)),
        space("y", sigma=1.0),
        space("x", sigma=1.0),
    )
    store = _build_store(kind, tmp_path, source, axes=axes, channel=None, attributes=())
    rows = asyncio.run(store.read_rows(0, 0, 6))
    order = np.argsort(rows["x"])
    assert rows["window"][order].tolist() == [0, 0, 1, 1, 2, 2]
    assert store.step_shape == (3,)


def test_rows_never_merge_across_steps_or_channels(store):
    n = store.level_info(7).rows
    rows = asyncio.run(store.read_rows(7, 0, n))
    assert set(rows["round"].tolist()) == {0, 1, 2}
    assert set(rows["channel"].tolist()) == {0, 1}
    keys = store.bricks(0).keys
    assert (np.diff(keys[:, 0] * 3 + keys[:, 1]) >= 0).all(), "channel, then step"


@pytest.mark.parametrize(
    ("dtype", "stored"), [("f4", "f4"), ("f8", "f8"), ("i4", "f8"), ("f2", "f4")]
)
def test_positions_keep_the_sources_type(tmp_path, kind, dtype, stored):
    source = table(200)
    source["x"] = (source["x"] + 123_456.7).astype(dtype)
    store = _build_store(kind, tmp_path, source)
    rows = asyncio.run(store.read_rows(0, 0, 200))
    assert rows["x"].dtype == np.dtype(stored)
    merged = asyncio.run(store.read_rows(5, 0, 10))
    assert merged["x"].dtype == np.dtype(stored)


def test_a_float32_mean_stays_in_its_cell(tmp_path, kind):
    """Far from zero float32 is coarser than a cell's edge is exact."""
    rng = np.random.default_rng(3)
    n = 20_000
    source = {
        # Float32 steps of 0.5 here, in cells of 1.
        "x": (rng.uniform(0, 60, n) + 8_000_000).astype("f4"),
        "y": rng.uniform(0, 60, n).astype("f4"),
    }
    axes = tuple(space(a, first_cell=1.0, sigma=0.3) for a in "yx")
    store = _build_store(
        kind,
        tmp_path,
        source,
        axes=axes,
        channel=None,
        attributes=(),
        block_size=4,
    )
    grid = store.grid
    for level in range(store.level_count):
        rows = asyncio.run(store.read_rows(level, 0, store.level_info(level).rows))
        position = np.column_stack([rows["y"], rows["x"]])
        bricks = store.bricks(level)
        keys = np.repeat(bricks.keys[:, 1:], bricks.counts, axis=0)
        np.testing.assert_array_equal(grid.base_cells(position) >> level, keys)


def test_page_positions_are_relative_to_the_grids_centre(store):
    page = _page(store, 0, 0)
    rows = asyncio.run(store.read_rows(0, 0, page.n_rows))
    absolute = np.column_stack([rows[a] for a in "zyx"])
    np.testing.assert_allclose(
        page.positions, absolute - store.grid.centre, rtol=0, atol=1e-3
    )
    assert page.positions.dtype == np.float32
    assert np.abs(page.positions).max() <= (store.grid.base * store.grid.shape).max()


# ---------------------------------------------------------------------------
# Rows that cannot be placed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("x", [np.nan, np.inf], r"2 row\(s\) with a position that is not finite"),
        ("sigma_y", [0.0, -1.0], r"2 row\(s\) with a sigma that is not finite or not"),
        ("sigma_y", [np.nan, 1e-60], r"2 row\(s\) with a sigma"),
        ("channel", [2, -1], r"2 row\(s\) with a channel outside 0 to 1"),
        ("round", [3, 7], r"2 row\(s\) with a value on a sliced axis that fits no"),
    ],
)
def test_bad_rows_are_counted_and_refused(kind, tmp_path, column, values, message):
    source = table(100)
    changed = source[column].astype("f8") if column == "sigma_y" else source[column]
    changed[[3, 60]] = values
    source[column] = changed
    with pytest.raises(ValueError, match=message):
        _build_store(kind, tmp_path, source)
    assert not (tmp_path / "levels").exists()


def test_a_null_is_not_a_value():
    source = pa.table(table(50))
    x = source.column("x").to_pylist()
    x[4] = None
    channel = source.column("channel").to_pylist()
    channel[7] = None
    source = source.set_column(0, "x", pa.array(x))
    at = source.column_names.index("channel")
    source = source.set_column(at, "channel", pa.array(channel))
    with pytest.raises(ValueError, match=r"1 row.*position.*1 row.*channel"):
        build_levels(source, None, **declaration())


def test_a_placeholder_position_is_refused():
    source = table(50)
    source["x"][3] = 1e30
    with pytest.raises(ValueError, match="placeholder for a missing value"):
        build_levels(source, None, **declaration())


@pytest.mark.parametrize(
    ("column", "values"),
    [("x", ["a"] * 50), ("channel", np.linspace(0, 1, 50))],
)
def test_a_column_of_the_wrong_type_is_refused(column, values):
    source = pa.table(table(50) | {column: values})
    with pytest.raises(ValueError, match=f"column '{column}' is"):
        build_levels(source, None, **declaration())


def test_an_empty_source_is_refused():
    source = pa.table(table(5)).slice(0, 0)
    with pytest.raises(ValueError, match="no rows"):
        build_levels(source, None, **declaration())


def test_a_brick_over_the_limit_is_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setattr(_build, "MAX_BRICK_ROWS", 100)
    with pytest.raises(ValueError, match=r"a brick of level 0 has .* at most 100"):
        build_levels(table(), tmp_path / "levels", **declaration())
    assert list(tmp_path.iterdir()) == []


def test_more_bricks_than_a_key_holds_are_refused():
    source = table(20)
    source["x"][0] = 4097 * 2048.0
    with pytest.raises(ValueError, match="at most 4096 along an axis"):
        build_levels(source, None, **declaration())


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def _same(a, b):
    for x, y in zip(a.levels, b.levels, strict=True):
        assert list(x.columns) == list(y.columns)
        for name in x.columns:
            np.testing.assert_array_equal(x.columns[name], y.columns[name])


def test_every_kind_of_source_gives_the_same_levels(tmp_path):
    source = table()
    expected = build_levels(source, None, **declaration())
    rows = pa.table(source)
    pq.write_table(rows, tmp_path / "source.parquet", row_group_size=700)
    _same(expected, build_levels(tmp_path / "source.parquet", None, **declaration()))
    _same(
        expected, build_levels(str(tmp_path / "source.parquet"), None, **declaration())
    )
    _same(expected, build_levels(rows, None, **declaration()))
    _same(
        expected,
        build_levels(rows.to_batches(max_chunksize=300), None, **declaration()),
    )


def test_a_few_huge_batches_are_cut(monkeypatch, tmp_path):
    source = table()
    expected = build_levels(source, None, **declaration())
    monkeypatch.setattr(_build, "_BATCH_ROWS", 333)
    _same(expected, build_levels([pa.table(source)], None, **declaration()))


def test_an_iterator_is_refused():
    with pytest.raises(TypeError, match="read once"):
        build_levels(iter([pa.table(table(10))]), None, **declaration())


def test_a_source_that_changes_is_noticed(tmp_path):
    class Changing:
        reads = 0

        def __iter__(self):
            # The schema is read once, then the rows twice.
            Changing.reads += 1
            yield pa.table(table(500, seed=0 if Changing.reads < 3 else 1))

    with pytest.raises(ValueError, match="changed between two reads"):
        build_levels(Changing(), tmp_path / "levels", bucket_rows=50, **declaration())
    assert not (tmp_path / "levels").exists()


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def test_an_existing_folder_is_not_replaced_unasked(tmp_path):
    out = tmp_path / "levels"
    build_levels(table(100), out, **declaration())
    with pytest.raises(FileExistsError, match="overwrite=True"):
        build_levels(table(100), out, **declaration())
    store = build_levels(table(200), out, overwrite=True, **declaration())
    assert store.n_localizations == 200


def test_what_an_interrupted_build_left_is_replaced(tmp_path):
    left = tmp_path / "levels.partial"
    (left / "buckets").mkdir(parents=True)
    (left / "buckets" / "0.arrow").write_bytes(b"junk")
    build_levels(table(100), tmp_path / "levels", **declaration())
    assert [p.name for p in tmp_path.iterdir()] == ["levels"]


def test_a_failed_build_does_not_look_finished(tmp_path, monkeypatch):
    def fail(self, rows, level):
        raise RuntimeError("no")

    monkeypatch.setattr(_build._Build, "_merged", fail)
    with pytest.raises(RuntimeError, match="no"):
        build_levels(table(100), tmp_path / "levels", **declaration())
    assert not (tmp_path / "levels").exists()


def test_too_many_buckets_are_refused_with_a_number_that_works(tmp_path, monkeypatch):
    monkeypatch.setattr(_build, "_open_file_limit", lambda: _build._SPARE_FILES + 4)
    with pytest.raises(ValueError, match=r"Use bucket_rows=([\d,]+)") as error:
        build_levels(table(), tmp_path / "a", bucket_rows=100, **declaration())
    need = int(str(error.value).rsplit("=", 1)[1].rstrip(".").replace(",", ""))
    build_levels(table(), tmp_path / "a", bucket_rows=need, **declaration())


@pytest.mark.parametrize("n_levels", [1, 3])
def test_fewer_levels(kind, tmp_path, n_levels):
    out = None if kind == "memory" else tmp_path / "levels"
    store = build_levels(table(200), out, n_levels=n_levels, **declaration())
    assert store.level_count == n_levels
    assert store.n_localizations == 200


@pytest.mark.parametrize("n_levels", [0, 9])
def test_impossible_levels_are_refused(n_levels):
    with pytest.raises(ValueError, match="allows 1 to 8 levels"):
        build_levels(table(20), None, n_levels=n_levels, **declaration())


def test_the_files_are_plain_parquet(tmp_path):
    build_levels(table(), tmp_path / "levels", **declaration())
    names = pq.read_schema(tmp_path / "levels/level_0.parquet").names
    assert names == [
        *"zyx",
        *(f"sigma_{a}" for a in "zyx"),
        "channel",
        "round",
        "photons",
    ]
    names = pq.read_schema(tmp_path / "levels/level_2.parquet").names
    assert names == [
        *"zyx",
        "weight",
        *(f"cov_{p}" for p in ("zz", "zy", "zx", "yy", "yx", "xx")),
        "channel",
        "round",
        "first_row",
        "row_count",
    ]


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------


def test_a_store_opens_by_its_path(tmp_path):
    built = build_levels(table(), tmp_path / "levels", **declaration())
    store = GaussianSplatParquetStore(path=str(tmp_path / "levels"))
    assert store.declaration == built.declaration
    assert store.grid == built.grid
    # Two stores of the same files are two coordinate systems.
    a, b = (s.data_coordinate_system.axes for s in (built, store))
    assert not {x.id for x in a} & {x.id for x in b}


def test_one_level_file_opens_alone(tmp_path):
    build_levels(table(), tmp_path / "levels", n_levels=1, **declaration())
    store = GaussianSplatParquetStore(path=str(tmp_path / "levels/level_0.parquet"))
    assert store.level_count == 1


def _rewrite(path, change=lambda t: t, metadata=True, statistics=True, groups=None):
    f = pq.ParquetFile(path)
    tables = [
        f.read_row_group(g).replace_schema_metadata(None)
        for g in range(f.num_row_groups)
    ]
    entry = f.metadata.metadata[b"cellier"]
    f.close()
    tables = groups(tables) if groups else [change(t) for t in tables]
    with pq.ParquetWriter(
        path, tables[0].schema, write_statistics=statistics
    ) as writer:
        for t in tables:
            writer.write_table(t, row_group_size=2**30)
        if metadata:
            writer.add_key_value_metadata({"cellier": entry.decode()})


def test_files_of_another_tool_open_with_a_declaration(tmp_path):
    """Without the footer entry the declaration and the origin are given."""
    built = build_levels(table(), tmp_path / "levels", **declaration())
    for path in (tmp_path / "levels").iterdir():
        _rewrite(path, metadata=False)
    with pytest.raises(ValueError, match=r"no 'cellier' footer entry"):
        GaussianSplatParquetStore(path=str(tmp_path / "levels"))
    store = GaussianSplatParquetStore(
        path=str(tmp_path / "levels"),
        declaration=built.declaration,
        origin=built.origin,
    )
    for level in range(8):
        for a, b in zip(built.bricks(level), store.bricks(level), strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"statistics": False}, "no minimum and maximum of"),
        (
            {"groups": lambda t: [pa.concat_tables(t[:2]), *t[2:]]},
            "must be one brick|span more than one brick",
        ),
        (
            {"groups": lambda t: [t[0].slice(0, 1), t[0].slice(1), *t[1:]]},
            r"1 brick\(s\) more than once",
        ),
        ({"change": lambda t: t.drop_columns(["sigma_x"])}, "no column.*sigma_x"),
    ],
)
def test_a_file_that_is_not_bricked_is_refused(tmp_path, kwargs, message):
    build_levels(table(), tmp_path / "levels", **declaration())
    path = tmp_path / "levels/level_0.parquet"
    _rewrite(path, **kwargs)
    with pytest.raises(ValueError, match=message):
        GaussianSplatParquetStore(path=str(tmp_path / "levels"))


def test_levels_in_the_wrong_order_are_refused(tmp_path):
    build_levels(table(), tmp_path / "levels", **declaration())
    folder = tmp_path / "levels"
    (folder / "level_1.parquet").rename(folder / "keep")
    (folder / "level_2.parquet").rename(folder / "level_1.parquet")
    with pytest.raises(ValueError, match="says it is level 2; expected 1"):
        GaussianSplatParquetStore(path=str(folder))


def test_a_missing_folder_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no level_0\.parquet"):
        GaussianSplatParquetStore(path=str(tmp_path / "nothing"))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _dense(tmp_path, **kwargs):
    rng = np.random.default_rng(0)
    n = 30_000
    source = {a: rng.uniform(0, 2000, n) for a in "xy"}
    axes = tuple(space(a, sigma=5.0) for a in "yx")
    return build_levels(
        source,
        tmp_path / "levels",
        **declaration(axes=axes, channel=None, attributes=()),
    ).model_copy(update=kwargs)


def test_the_pages_of_a_brick_share_one_read(tmp_path):
    store = _dense(tmp_path, cache_bytes=0)
    assert store.bricks(0).counts[0] == 30_000

    async def go():
        requests = [GaussianSplatPageRequest(None, None, 0, 0, p) for p in range(8)]
        return await asyncio.gather(*(store.get_data(r) for r in requests))

    pages = asyncio.run(go())
    assert sum(p.n_rows for p in pages) == 30_000
    assert store._reads.n_reads == 1


def test_a_cancelled_page_leaves_the_others_alone(tmp_path):
    store = _dense(tmp_path, cache_bytes=0)

    async def go():
        requests = [GaussianSplatPageRequest(None, None, 0, 0, p) for p in range(4)]
        tasks = [asyncio.ensure_future(store.get_data(r)) for r in requests]
        await asyncio.sleep(0)
        tasks[0].cancel()
        return await asyncio.gather(*tasks, return_exceptions=True)

    first, *others = asyncio.run(go())
    assert isinstance(first, asyncio.CancelledError)
    assert [p.n_rows for p in others] == [PAGE_ROWS] * 3


def test_decoded_bricks_are_kept_up_to_a_limit(tmp_path):
    store = _dense(tmp_path, cache_bytes=10**8)
    _page(store, 0, 0, 0)
    _page(store, 0, 0, 1)
    assert store._reads.n_reads == 1
    store = GaussianSplatParquetStore(path=store.path, cache_bytes=0)
    _page(store, 0, 0, 0)
    _page(store, 0, 0, 1)
    assert store._reads.n_reads == 2


def test_a_failed_read_is_tried_again(tmp_path):
    store = _dense(tmp_path)
    original = type(store._files[0]).fetch
    calls = []

    async def flaky(self, group, columns):
        calls.append(group)
        if len(calls) == 1:
            raise OSError("no connection")
        return await original(self, group, columns)

    store._files[0].fetch = flaky.__get__(store._files[0])
    with pytest.raises(OSError, match="no connection"):
        _page(store, 0, 0)
    assert _page(store, 0, 0).n_rows == PAGE_ROWS


def test_reading_past_the_end_is_refused(store):
    n = store.n_localizations
    with pytest.raises(IndexError, match=f"has {n} rows"):
        asyncio.run(store.read_rows(0, n - 1, 2))
    with pytest.raises(IndexError, match="levels 0 to 7"):
        store.bricks(8)


def test_a_remote_store_gives_the_same_pages(tmp_path):
    """Through fsspec's in-memory file system: one range a brick."""
    fsspec = pytest.importorskip("fsspec")
    local = build_levels(table(), tmp_path / "levels", **declaration())
    fs = fsspec.filesystem("memory")
    fs.put(str(tmp_path / "levels"), "/cellier_test_levels", recursive=True)
    try:
        store = GaussianSplatParquetStore(path="memory://cellier_test_levels")
        assert store.level_count == 8
        for level in (0, 3):
            a, b = _page(local, level, 1), _page(store, level, 1)
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.covariance, b.covariance)
    finally:
        fs.rm("/cellier_test_levels", recursive=True)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def test_a_store_round_trips_through_json(store):
    from pydantic import TypeAdapter

    text = store.model_dump_json(by_alias=True)
    back = TypeAdapter(DataStoreType).validate_json(text)
    assert type(back) is type(store)
    assert back.data_coordinate_system == store.data_coordinate_system
    for level in (0, 4):
        for a, b in zip(store.bricks(level), back.bricks(level), strict=True):
            np.testing.assert_array_equal(a, b)


def test_a_deep_copy_reads_on_its_own(store):
    copy = store.model_copy(deep=True)
    assert copy._reads is not store._reads
    np.testing.assert_array_equal(
        _page(copy, 0, 0).positions, _page(store, 0, 0).positions
    )


def test_the_store_describes_itself(store):
    rows = dict(store.dataset_info().rows)
    assert rows["Localizations"] == "5,000"
    assert rows["Channels"] == "a, b"
    assert rows["Steps of round"] == "3"
    assert "cell 32 x 32 x 32" in rows["Levels: Level 1"]


def test_an_empty_memory_store_is_refused():
    store = build_levels(table(50), None, **declaration())
    columns = {k: v[:0] for k, v in store.levels[0].columns.items()}
    with pytest.raises(ValueError, match="at least one localization"):
        MultiscaleGaussianSplatMemoryStore(
            declaration=store.declaration, levels=[{"columns": columns}]
        )


# ---------------------------------------------------------------------------
# The grid and the estimates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [2, 3])
def test_morton_order_nests(d):
    """The cells of a coarse cell are one run, at every level."""
    rng = np.random.default_rng(0)
    cells = rng.integers(0, 2**20, (2000, d))
    key = _grid.morton(cells)
    assert len(np.unique(key)) == len(np.unique(cells, axis=0))
    for level in (1, 5, 12):
        np.testing.assert_array_equal(key >> (d * level), _grid.morton(cells >> level))


def test_the_estimate_is_what_is_built(capsys):
    source = table()
    kwargs = declaration()
    estimates = estimate_levels(
        source, first_cell_factors=(1.0, 2.0), block_sizes=(64, 128), **kwargs
    )
    assert len(estimates) == 4
    assert "first_cell" in capsys.readouterr().out
    kwargs["axes"] = (steps(), *(space(a, first_cell=64.0) for a in "zyx"))
    store = build_levels(source, None, block_size=64, **kwargs)
    (found,) = (
        e for e in estimates if e.first_cell == (64.0,) * 3 and e.block_size == 64
    )
    assert found.refused == ""
    assert found.n_levels == store.level_count
    assert found.bricks == store.level_info(0).bricks
    assert found.largest_brick == store.bricks(0).counts.max()
    rows = sum(store.level_info(k).rows for k in range(1, store.level_count))
    assert found.extra_rows == pytest.approx(rows / store.n_localizations)
    assert found.cell_px == 0.0, "all of it fits the row budget"


def test_the_estimate_says_what_would_be_refused(monkeypatch):
    from cellier.data.gaussian_splat import _estimate

    monkeypatch.setattr(_estimate, "MAX_BRICK_ROWS", 100)
    (found,) = estimate_levels(
        table(),
        first_cell_factors=(1.0,),
        block_sizes=(128,),
        show=False,
        **declaration(),
    )
    assert "a brick of" in found.refused


def test_the_estimate_finds_the_zoom_at_the_budget():
    """Uniform rows: the window holds its share of the area."""
    rng = np.random.default_rng(0)
    n = 200_000
    source = {a: rng.uniform(0, 10_000, n) for a in "xy"}
    (found,) = estimate_levels(
        source,
        axes=tuple(space(a, sigma=5.0) for a in "yx"),
        channel=None,
        first_cell_factors=(1.0,),
        block_sizes=(128,),
        max_rows=50_000,
        window_px=(100, 100),
        show=False,
    )
    # A quarter of the rows is half the width: 5,000 over 100 px.
    assert found.unit_per_px == pytest.approx(50.0, rel=0.03)
    assert found.cell_px == pytest.approx(32 / found.unit_per_px)
