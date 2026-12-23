# Draw single-molecule localizations

A **Gaussian splat visual** draws a table of localizations (SMLM, PALM, STORM,
DNA-PAINT, MINFLUX) as Gaussians of light. Each row is a Gaussian with the
localization's own precision, and overlapping rows add up. Nothing is binned
into an image first, so you can zoom in as far as the data goes.

Tables of hundreds of millions of rows are drawn by *levels*: rows that are
closer than a pixel are drawn as one merged row, which keeps their number, mean
and covariance. cellier builds the levels and chooses among them as you move.

## The short version

```python
from cellier.convenience import GaussianSplatControl, Viewer
from cellier.data import ChannelColumn, DownsampledAxis, build_levels
from cellier.scene.dims import spatial_axes
from cellier.transform import Axis
from cellier.visuals import GaussianSplatChannelAppearance

store = build_levels(
    "localizations.parquet",
    "levels/",                       # a folder; None builds in memory
    axes=[
        DownsampledAxis(
            Axis(name=name, axis_type="space", unit="nanometer"),
            column=name,             # the column with the positions
            sigma=f"sigma_{name}",   # a column, or one number for every row
            first_cell=32.0,         # nanometres: see below
        )
        for name in "zyx"
    ],
    channel=ChannelColumn("channel", names=("Tomm20", "Lamin")),
    attributes=["photons"],          # kept, and shown when a row is picked
    drop=["frame"],                  # not copied
)

viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("z", "y", "x"))
viewer.add_gaussian_splat_multiscale(
    store,
    channels={
        0: GaussianSplatChannelAppearance(contrast_limits=(0, 0.06), color="magenta"),
        1: GaussianSplatChannelAppearance(contrast_limits=(0, 0.06), color="#00ff66"),
    },
    controls=[GaussianSplatControl(fields=["color", "contrast_limits", "fit_to_view"])],
)
```

Complete examples are in `examples/gaussian_splat/`:
`localizations_viewer.py`, `localizations_ortho_viewer.py`, and for a notebook
`localizations_marimo.py` (marimo) and `localizations_jupyter.ipynb` (JupyterLab).

A built folder is opened again with `GaussianSplatParquetStore(path="levels/")`:
the declaration is in the files. Each level is one ordinary Parquet file. DuckDB, polars and pyarrow read
them; fastparquet cannot read their number encoding.

## Declare the columns

**Every column has exactly one role.** A column without one is an error that
lists them, so a misspelled or forgotten column is never quietly ignored.

| Role | What it is | In the merged rows |
|---|---|---|
| `DownsampledAxis` | a spatial axis; two or three of them | merged into cells |
| `SlicedAxis` | a short discrete axis: a round, a time window | never merged |
| `channel=` | which channel a row belongs to; `None` is one channel | never merged |
| `attributes=` | anything else to keep | not there; a pick reads them |
| `drop=` | not copied | |

- `sigma` is a standard deviation in the units of the positions. One column
  serves one axis: if your file has a single lateral uncertainty, give the y
  and x axes a copy each, or use one number.
- A channel is an integer from 0. It is not an axis of the scene: which
  channels are drawn is the visual's `channels`.
- A `SlicedAxis` takes `values=(...)`, the exact steps, or `edges=(...)`, windows.
  Its position is the step number, 0, 1, 2 and so on; a visual's `transform`
  turns that into a time. At most 256 steps in all.
- Rows that cannot be placed (a position or sigma that is not finite, a channel
  out of range, a frame in no window) are an error with their number. Filter the
  table first.

## Choose `first_cell` and `block_size`

`first_cell` is the size of the cells of level 1, where rows begin to merge.
Cells double at every further level. Level 0 is always the localizations
themselves, so a large `first_cell` loses nothing close up.

- **Choose the `first_cell` that is about 4 screen pixels at the zoom where
  everything in view is too many rows** (`max_rows`, 3 million). Smaller cells
  only add levels that nearly repeat level 0.
- Per axis, in that axis's data units: for x and y in 100 nm pixels, 32 nm is
  `0.32`.

`block_size` is how many cells there are along the side of a brick, the piece
that is loaded at once. The default is 128.

- Use 256 for **sparse** data, where bricks hold few rows and waste GPU memory.
  It also allows one more level.
- A brick may hold 524,288 rows. A build that would pass that is refused before
  any work: use a smaller `block_size` or `first_cell`.

`estimate_levels` prints what different choices would cost for your table. It
chooses nothing:

```python
from cellier.data import estimate_levels

estimate_levels("localizations.parquet", axes=axes, channel=channel)
```

Building reads the file a few times and sorts `bucket_rows` rows at a time, with
about 500 bytes of memory for each. 600 million rows took 10 minutes on a laptop.

## Contrast

`contrast_limits` are densities, in **localizations per square data unit**: per
square nanometre if your positions are in nanometres. They are required, and
nothing changes them behind your back. Ways to find them:

- `estimate_contrast_limits(store, level=0, axis="z", pixel_size=20.0,
  percentile=99.5, transform=None)` returns limits for every channel, as seen
  along an axis with a pixel size.
- The **Fit to current view** button of `GaussianSplatControl` (the field
  `"fit_to_view"`), or `viewer.controller.fit_gaussian_splat_contrast([visual.id])`,
  sets them once from what is drawn now.

A density depends on the view: more lies along the line of sight at a low angle,
and peaks are higher at a high zoom. Expect to set the limits again after a large
change of zoom.

In a perspective view a pixel holds the same density at every distance from the
camera. `depth_falloff` above 0 dims what is far; the limits then have their
meaning only at the point the camera looks at.

## 2D views

`depth_projection` of `MultiscaleGaussianSplatAppearance` says what a 2D view of 3D data
adds up:

- `"full"` (default): every depth. The slider of the hidden axis changes
  nothing.
- `"slab"`: the scene's slab, the slider position and its thickness to each
  side. At a thickness of 0 nothing is drawn, with a warning.

Sliders of sliced axes always apply.

A merged row stands for its whole cell, so a slab thinner than a cell also shows
light from up to about a cell outside it. Zoom in, or set `force_level=1`, to
make it exact. In an overview of one data set, the light differed from the exact
slab's by about 1.5% for a slab of 100 nm and 2% for one of 30 nm.

In an `OrthoViewer` the three 2D panels are `"full"` too, unless you pass
`"slab"`. Each panel has GPU memory of its own.

## Over or under other objects

Splats are light added to the picture, at their place in the drawing order. They
write no depth and hide nothing. In 3D, what was drawn before them and wrote
depth hides the splats behind it; `depth_test=False` turns that off.

**Over a volume**, stop the volume writing depth and draw it first
(`depth_write=False`, `render_order=-1`), or blocks of it hide the splats. See
[Draw objects over a maximum projection](overlay_on_projection.md).

**Over a surface with ambient occlusion**, the splats are darkened with the
surface behind them, since the occlusion multiplies the finished picture. To
keep their light, exclude the surface, which also leaves it unshaded:

```python
viewer.controller.set_visual_ambient_occlusion(mesh.id, False)
```

The default `render_order` is 1. Objects with a higher one are drawn over the
splats.

## Highlight a region

```python
from cellier.visuals import GaussianSplatHighlight, GaussianSplatSphere

viewer.controller.set_gaussian_splat_highlight(
    visual.id,
    GaussianSplatHighlight(
        shape=GaussianSplatSphere(center=(0, 1000, 2000), radius=300),
        color="yellow",
        contrast_limits=(0, 0.06),
    ),
)
```

What is inside is drawn in the highlight's colour; with `mode="keep"` only what
is inside is drawn. The shape is in data coordinates, the axes in declared order.
`GaussianSplatBox(low=..., high=...)` is the other shape. A merged row is in or
out by its mean, so the edge is as coarse as the cells drawn. `None` removes it.

## Picking

A `GaussianSplatPickEvent` has the localization under the pointer: the row with
the largest mass at that pixel. `pick_info.level` is 0 for a single localization;
above 0 the row is a merge of `row_count` localizations, and `pick_info.rows`
holds the first 1,000 of them with their attributes.

```python
from cellier.events import GaussianSplatPickEvent

viewer.on_pick(viewer.canvases[0], GaussianSplatPickEvent, print)
```

## Large data, and speed

- `MultiscaleGaussianSplatRenderConfig.gpu_budget_bytes` (1 GiB) is the GPU memory of a
  visual. It takes less when the data is smaller.
- `max_rows` (3 million) is how many rows a view aims for. Over it, 2D views and
  orthographic 3D views are one level coarser everywhere; a perspective view is
  coarser away from the camera.
- `max_channels` (4) is how many channels may be visible at once.
- `camera_motion` says what is drawn while a 3D camera moves.
  `"half_resolution"` (default) helps close up, where the cost is the pixels
  covered; zoomed out it can be a little slower than `"full"`. `"coarse"` draws
  one level coarser.
- For files behind a URL, raise the number of reads in flight:
  `SchedulerConfig(max_in_flight=128)`.

## Not supported

- Colour by an attribute, selections by attribute, and weights other than 1.
- Outlines: a Gaussian splat visual writes no ids to outline.
- Transforms that are not affine on a downsampled axis.
- Changing the windows of a `SlicedAxis`, or a `first_cell`, without building
  again.
