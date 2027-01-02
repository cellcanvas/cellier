# Show a viewer in a terminal

A cellier viewer can run inside a terminal, with its sliders and controls next
to the picture. Over `ssh` this shows data on a remote machine without a
window, a browser or a forwarded port: the remote machine draws, and the
pictures travel through the terminal.

You need:

- **Ghostty**, or **the terminal of VS Code** with the setting
  `terminal.integrated.enableImages` turned on. Other terminals show no
  pictures, and the viewer says so.
- macOS or Linux on the machine that runs cellier. It draws on that machine's
  GPU.
- The extra package: `pip install "cellier[terminal]"`.

## From the shell

Make the viewer with `gui="terminal"` and show it with `run_terminal`:

```python
from cellier.convenience import (
    Layout, Viewer, axis_values_from_viewer, run_terminal
)
from cellier.convenience.gui import build_canvas_widget

viewer = Viewer(
    spatial_axes("z", "y", "x"), displayed_axes=("z", "y", "x"), gui="terminal"
)
viewer.add_image(...)
canvas = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
run_terminal(viewer, Layout.single(canvas))
```

The viewer takes over the terminal until you close it, and then gives it back
as it was. `examples/convenience/simple_image_viewer_terminal.py` is a whole
script. What the program prints meanwhile goes to a log file, whose path is
shown at the end.

| Key | Does |
|---|---|
| `q`, Ctrl+C | close |
| `d` | switch between 2D and 3D |
| `f` | fit the data in the view |
| `p` | hide or show the side panels |
| up, down | go from the picture to the controls, and from one to the next |
| left, right | change the control; with Shift in larger steps |
| Enter | open a list, flip a switch, press a button |
| digits | type a value, then Enter |
| `#` | type a color, as `#rrggbb`, then Enter |
| Escape | back to the picture |
| Ctrl+L | draw everything again |

The mouse works on the picture as in a window, and on the controls.

On a color, Enter opens a grid of colors, where you can also type a name such as
`orange`. Where a row has several numbers or buttons, Enter takes the next number,
and left and right choose a button. The limits of a render plane say `data`
where it has none: type a number to set one, and Delete takes it away again.

## From an IPython prompt

`show_terminal` puts the viewer into a second pane and returns to the prompt:

```python
handle = show_terminal(viewer, layout)

image.appearance.visible = False   # shows in the pane at once
handle.close()                     # the viewer and its data stay
handle = show_terminal(viewer, layout)
```

In Ghostty on a Mac, and inside tmux, it opens the pane itself. Elsewhere, so in
VS Code and over `ssh`, it prints what to do and waits: split the terminal, or
connect a second time, and run this there:

```bash
cellier-pane
```

The pane then waits for viewers, one after the other. Ctrl+C ends it.

The viewer shares the prompt's event loop, so its picture stands still while a
cell runs. Inside a long cell, call `handle.update()` now and then.

## Over ssh

Nothing needs to be set up: connect, and run the script or IPython on the
remote machine. The viewer notices that it cannot share memory with the
terminal, and sends compressed pictures as text. Two settings make moving
smoother. cellier does not set them for you.

**Fewer pixels while something moves.** When it comes to rest the picture is
sharp again:

```python
reduce = viewer.controller.render_config.reduce_canvas_resolution_while_moving
reduce.pixel_ratio = 1.0
reduce.camera_3d = reduce.camera_2d = reduce.dims = True
```

| Your terminal | `pixel_ratio` | `camera_3d` | `camera_2d`, `dims` |
|---|---|---|---|
| Ghostty, same machine | 1 | on | off |
| Ghostty, over `ssh` | 1 | on | on |
| VS Code, same machine or `ssh` typed in its terminal | 1 | on | off |
| VS Code, connected with Remote-SSH | 0.5 | on | on |

On the same machine this matters for large volumes only.

**No delay by ssh itself.** OpenSSH 9.5 and newer sends what the terminal
answers in steps of 20 ms, to hide the rhythm of your typing. Each picture
waits for such an answer. This line in `~/.ssh/config` on your own machine turns
it off for one host, and with it that protection:

```
Host my-gpu-machine
    ObscureKeystrokeTiming no
```

### Draw there, or here?

- **Draw on the remote machine**, as above, when the data is large and lives
  there, and the network has about 100 Mbit/s or more. Only pictures travel.
- **Draw on your own machine**, with cellier installed there and the remote store
  opened over the network, when the connection is slow or far away. Every
  action in a remote viewer takes at least one trip to the other machine and
  back before you see it.
- **Annotate** with the viewer on your own machine if the connection is slow: paint
  that appears late is hard to guide.

## In tmux

It works inside tmux 3.4 or newer, in Ghostty, if tmux sends true color. Put
this in the `tmux.conf` of the machine where tmux runs, then detach and attach
again:

```
set -as terminal-features ',*:RGB'
```

tmux has to run on the same machine as cellier: connect first, then start tmux.

The mouse then moves in steps of one character cell, so painting is coarse.
Inside tmux in VS Code's terminal the viewer refuses to start.

## If something is wrong

| What you see | Try |
|---|---|
| "This terminal shows no pictures" | VS Code: turn on `terminal.integrated.enableImages` and open a new terminal |
| a garbled prompt after the program was killed | `reset` |
| no second pane in Ghostty on a Mac | macOS asks once whether the terminal may control Ghostty: allow it |
| VS Code's terminal takes nothing any more after you resized it, not even in the shell | open a new terminal. VS Code stops a terminal that is resized while it decodes a picture. The viewer sends none until the size has settled, so this should be rare |
| the picture stops for a while | the connection is stuck; the viewer goes on by itself when the terminal answers |

## Choosing the values yourself

`run_terminal` and `show_terminal` ask the terminal what it can do and pick
from that. Three arguments override it: `transport` (`"shared_memory"` or
`"text"`), `pixel_ratio` (screen pixels per point at rest) and `in_flight`
(pictures on their way at once, 1 to 3). See
[the API](../api/convenience.md#showing-a-viewer).

## What it does not do yet

One canvas per viewer, so no `OrthoViewer`, and no brush for painting. Windows
is not supported.
