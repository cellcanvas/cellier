# Draw objects over a maximum projection

In 3D, a maximum-intensity (MIP) image shows the brightest voxel along each
ray, and by default it also writes that voxel's depth. Points, lines and
meshes inside the volume are then cut where the voxel is in front of them.
The brightest voxel jumps from one voxel to the next, so the cuts look like
small blocks.

To keep the objects whole, stop the image writing depth and draw it first.

## The short version

```python
from cellier.convenience import Viewer
from cellier.convenience.gui import ImageControl
from cellier.scene.dims import spatial_axes
from cellier.visuals import (
    InMemoryImageAppearance,
    InMemoryImageSingleAppearance,
    PointsMarkerAppearance,
)

viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("z", "y", "x"))
viewer.add_image(
    image_store,
    appearance=InMemoryImageAppearance(
        depth_write=False,   # the image hides nothing drawn after it
        render_order=-1,     # and it is drawn first
    ),
    single=InMemoryImageSingleAppearance(render_mode="mip", clim=(0.0, 1.0)),
    controls=[ImageControl(fields=["visible", "depth_write", "clim"])],
)
viewer.add_points(points_store, PointsMarkerAppearance(size=5.0))
```

Both settings are needed. Without depth, two objects of the same
`render_order` are drawn in the order of their distance from the camera. That
order changes as you orbit, and the image would cover the points from some
sides only.

`MultiscaleImageAppearance` has the same two fields. The same holds
for [localizations](localizations.md) in place of the points.

## Switch it in the viewer

Name `"depth_write"` in `ImageControl(fields=[...])` to show the **Writes
depth** checkbox. It is the model's `appearance.depth_write`, so this does the
same:

```python
viewer.controller.update_appearance_field(image.id, "depth_write", False)
```

## What to expect

- The objects show through the whole volume: an image that writes no depth
  does not hide what is behind it.
- The image still tests depth, with one voxel per ray. Where the brightest
  voxel is in front of an opaque mesh the image covers the mesh, dark voxels
  too. Where it is behind, the mesh shows and the image does not. Both can
  happen side by side on one surface, as speckles.
- The mesh keeps its depth where the image covers it. Objects behind the mesh
  stay hidden there, although the mesh itself is not seen.
- With several channels composited, the image never writes depth, whatever
  the field says.
- Two MIP images with `transparency_mode="blend"` depend on their draw order
  when they write no depth: the later one covers the other. Use `"add"`, or
  give them different values of `render_order`.
- In a 2D view everything lies at one depth, so `render_order` decides.
