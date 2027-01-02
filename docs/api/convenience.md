# Convenience

The convenience API builds a viewer with little code. It is designed to provide a single way to declare a viewer configuration and show it on any of the GUI backends (Qt, Anywidget and the terminal).

## Viewers

A `Viewer` holds one scene; an `OrthoViewer` holds four that share one world coordinate system (three orthogonal 2D slices and a 3D view).

::: cellier.convenience.Viewer
::: cellier.convenience.OrthoViewer

## Showing a viewer

There is one function per place a viewer can appear. The first word says whether it waits.

| Where the viewer appears | Waits until it is closed | Returns at once, with a handle |
|---|---|---|
| a Qt window | `run_qt` | `show_qt` |
| a notebook cell | | `show_notebook` |
| a terminal | `run_terminal` | `show_terminal`, in a second pane |

`run_qt` runs the event loop, the loop that draws, loads data and reacts to the mouse, so it is for scripts. At an IPython prompt or in a notebook that loop is there already, and `show_qt`, `show_notebook` and `show_terminal` add the viewer to it. `run_terminal` is for scripts too; see [Show a viewer in a terminal](../How_To/terminal_viewer.md).

```python
handle = show_qt(viewer, layout)
handle.close()                     # or the window's X: the data, camera and settings stay
handle = show_qt(viewer, layout)   # back as it was, with a new handle
viewer.controller.close()          # finished: frees the memory
```

A viewer stays on the screen until it is closed, also if the handle is not kept.

::: cellier.convenience.run_qt
::: cellier.convenience.show_qt
::: cellier.convenience.show_notebook
::: cellier.convenience.run_terminal
::: cellier.convenience.show_terminal
::: cellier.convenience.ViewerHandle
::: cellier.convenience.TerminalViewerHandle

### One call for every place

`run` chooses among these functions by where it is called. The viewer has to be made for that place, which `guess_gui` finds out.

```python
viewer, layout = build(gui=guess_gui())
handle = run(viewer, layout)       # None when it waited, as in a script
```

::: cellier.convenience.run
::: cellier.convenience.guess_gui

### Options and state

::: cellier.convenience.SidecarOptions
::: cellier.convenience.StartupState

## Layout

A `Layout` describes what goes in the centre of the window and in each dock.

::: cellier.convenience.Layout
::: cellier.convenience.HStack
::: cellier.convenience.VStack
::: cellier.convenience.Grid

### Dock specs

::: cellier.convenience.AppearanceControls
::: cellier.convenience.OverlayControls
::: cellier.convenience.RenderControls
::: cellier.convenience.OrthoClippingControls

## Canvas builders

For an application that lays out its own window instead of using `Layout`:
each builder makes a viewer's canvas with its dims sliders, wired to the
viewer, on the viewer's toolkit.

::: cellier.convenience.gui.build_canvas_widget
::: cellier.convenience.gui.AnywidgetCanvasView
::: cellier.convenience.gui.build_ortho_grid_widget
::: cellier.convenience.gui.OrthoCanvasGrid

## Controls

The Controls are models to declare GUI widgets for updating model properties.

```python
viewer.add_image_multiscale(
    store,
    controls=[
        ImageControl(fields=["visible", "color_map", "clim"], decimals=0),
        LevelOfDetailControl(),
        BoundingBoxControl(),
        ClippingPlanesControl(),
    ],
)
```

::: cellier.convenience.Control

### Appearance fields

::: cellier.convenience.ImageControl
::: cellier.convenience.GaussianSplatControl
::: cellier.convenience.FieldControls

### Planes

::: cellier.convenience.ClippingPlanesControl
::: cellier.convenience.RenderPlanesControl

### Drawing and picking

::: cellier.convenience.BoundingBoxControl
::: cellier.convenience.OutlineControl
::: cellier.convenience.AmbientOcclusionControl
::: cellier.convenience.PickingControl

### Level of detail and loading

::: cellier.convenience.LevelOfDetailControl
::: cellier.convenience.LoadingIndicator
::: cellier.convenience.LoadingConfigControl

### Meshes and graphs

::: cellier.convenience.MeshSectionControl
::: cellier.convenience.MeshLodControl
::: cellier.convenience.TrailControl

### Dataset info

::: cellier.convenience.DatasetInfoControl

## Axis values

Utility functions to derive the values each dims slider can take from data a viewer holds. They return [`ContinuousAxisValues`](gui.md#cellier.gui.ContinuousAxisValues) and [`DiscreteAxisValues`](gui.md#cellier.gui.DiscreteAxisValues), keyed by world axis index.

::: cellier.convenience.axis_values_from_viewer
::: cellier.convenience.axis_values_from_ortho

## Window capture

To render a viewer to a PNG without a window, see [Capture screenshots](../How_To/capture_screenshots.md).

::: cellier.convenience.screenshot_window
