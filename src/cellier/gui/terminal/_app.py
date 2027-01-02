"""The Textual app round a viewer: its layout, its keys and its end."""

from __future__ import annotations

import asyncio
import sys
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any, ClassVar

from rich.console import ColorSystem
from textual._compositor import CompositorUpdate
from textual.app import App
from textual.containers import Horizontal
from textual.filter import Monochrome
from textual.widgets import Button, Static

from cellier.gui.terminal._canvas_widget import CanvasWidget, skip_holes
from cellier.gui.terminal._choices import LIST_LAYER
from cellier.gui.terminal._dims_panel import TOGGLE_CLASS
from cellier.gui.terminal._driver import TerminalDriver
from cellier.gui.terminal._loop import viewer_loop
from cellier.gui.terminal._row import ButtonRow
from cellier.gui.terminal._theme import THEME_NAME, terminal_theme

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.widget import Widget

    from cellier.gui.terminal._link import TerminalLink

#: How often to look whether the terminal has a new size, or is gone.
LOOK_S = 0.25
#: This long between two looks means that the machine slept, or the process was
#: stopped.  The terminal may have lost the pictures.
PAUSE_S = 5.0
#: How often to ask tmux whether another terminal shows its session.
CLIENTS_S = 2.0
#: How long closing waits for the terminal's answers to the last pictures.
LAST_ANSWERS_S = 1.0
#: Narrower than this, the side docks start hidden.
NARROW_COLUMNS = 80
#: The docks that ``p`` shows and hides.
SIDE_DOCK_CLASS = "side-dock"

HINTS = "q close   f fit   d 2D/3D   p panels   \u2193 controls   esc image"


class CloseButton(Button):
    """Closes on the press: a release may come after the terminal is back."""

    def on_mouse_down(self) -> None:
        self.press()


class ViewerApp(App):
    """One viewer on one terminal.

    Parameters
    ----------
    link : TerminalLink
        The terminal.
    build : Callable[[], Widget]
        Makes the layout.  Called inside the app.
    close : Callable[[], None]
        Closes the viewer, and with it this app.  For ``q`` and the button.
    fit : Callable[[], None]
        Fits the cameras.
    """

    CSS = f"""
    Screen {{ layers: base {LIST_LAYER}; }}
    #bar {{ height: 1; }}
    #status {{ width: 1fr; height: 1; padding: 0 1; color: $foreground 60%; }}
    #close {{ min-width: 0; width: 11; }}
    .{SIDE_DOCK_CLASS} {{ padding: 0 1; height: 1fr; }}
    .{SIDE_DOCK_CLASS}.left {{ border-right: solid $primary 40%; }}
    .{SIDE_DOCK_CLASS}.right {{ border-left: solid $primary 40%; }}
    """
    BINDINGS: ClassVar[list] = [
        ("q", "close_viewer", "Close"),
        ("ctrl+c", "interrupt", "Close"),
        ("f", "fit", "Fit"),
        ("p", "toggle_side_docks", "Panels"),
        ("d", "toggle_dims", "2D/3D"),
        ("ctrl+l", "redraw", "Redraw"),
        ("escape", "leave", "Image"),
        ("down", "app.focus_next", "Controls"),
        ("up", "app.focus_previous", "Controls"),
    ]
    ENABLE_COMMAND_PALETTE = False
    # Or a drag of the camera marks the controls.
    ALLOW_SELECT = False

    def __init__(
        self,
        link: TerminalLink,
        build: Callable[[], Widget],
        *,
        close: Callable[[], None],
        fit: Callable[[], None],
    ) -> None:
        super().__init__(driver_class=TerminalDriver)
        self.link = link
        #: What ended the app, if something went wrong.
        self.error: BaseException | None = None
        #: Ctrl+C ended it.
        self.interrupted = False
        #: The layout is on the terminal.
        self.started = asyncio.Event()
        self._build, self._close, self._fit = build, close, fit
        self._looked_at = time.monotonic()
        self._leaving_since: float | None = None
        self._task_factory: Any = None
        # Guessed from TERM, COLORTERM and NO_COLOR, which may be those of
        # another terminal and which ssh mostly does not pass on.
        self.console._color_system = ColorSystem.TRUECOLOR
        self._filters = [f for f in self._filters if not isinstance(f, Monochrome)]
        self.register_theme(terminal_theme(link.answers.colors))
        self.theme = THEME_NAME

    # -- running -----------------------------------------------------------------

    async def run_on_terminal(self) -> None:
        """Run until `close_app`, and raise what went wrong."""
        loop = asyncio.get_running_loop()
        self._task_factory = loop.get_task_factory()
        # Textual would take every print() of the process, here the user's.
        self._capture_stdout, self._capture_stderr = sys.stdout, sys.stderr
        try:
            await self.run_async()
        finally:
            loop.set_task_factory(self._task_factory)
        if self.error is not None:
            raise self.error

    def close_app(self) -> None:
        """End the app; the terminal is put back a moment later."""
        if self._leaving_since is None:
            self._leaving_since = time.monotonic()
            self._leave()

    @property
    def is_leaving(self) -> bool:
        """Whether `close_app` was called."""
        return self._leaving_since is not None

    def _leave(self) -> None:
        canvases = [w.canvas for w in self.canvas_widgets if w.canvas.surface is w]
        # All of them, and not only the first with answers due.
        due = [canvas.finish() for canvas in canvases]
        waited = time.monotonic() - self._leaving_since
        if any(due) and not self.link.lost and waited < LAST_ANSWERS_S:
            viewer_loop().call_later(0.01, self._leave)
        else:
            self.exit()

    def on_lost(self) -> None:
        """The terminal is gone."""
        self._close()

    def _handle_exception(self, error: Exception) -> None:
        # Textual would print a long traceback with local variables and return
        # as if nothing had happened.
        if self.error is None:
            self.error = error
        self._return_code = 1
        if self._exception is None:
            self._exception = error
            self._exception_event.set()
        self._close_messages_no_wait()

    def report(self, error: BaseException) -> None:
        """Show that an edit failed; the viewer goes on."""
        text = f"{type(error).__name__}: {error}"
        self.notify(text, severity="error", timeout=8, markup=False)

    def tell(self, text: str) -> None:
        """Say why something the user did had no effect."""
        self.notify(text, severity="warning", timeout=8, markup=False)

    # -- writing -----------------------------------------------------------------

    @property
    def mouse_in_pixels(self) -> bool:
        """Whether the mouse comes in pixels, and not in whole cells."""
        driver = self._driver
        return isinstance(driver, TerminalDriver) and driver.mouse_in_pixels

    def write_to_terminal(self, text: str) -> None:
        """Write *text* in turn with Textual's own output."""
        thread = getattr(self._driver, "_writer_thread", None)
        if thread is not None and thread.is_alive():
            self._driver.write(text)
        else:
            self.link.write(text)

    def _display(self, screen: Any, renderable: Any) -> None:
        # Private to Textual: everything it paints goes through here.
        if not isinstance(renderable, CompositorUpdate):
            super()._display(screen, renderable)
            return
        if self.link.settings.layer == "above":
            render = renderable.render_segments
            renderable.render_segments = lambda console: skip_holes(render(console))
        super()._display(screen, renderable)
        for widget in self.canvas_widgets:
            widget.painted(renderable)

    # -- what it shows -----------------------------------------------------------

    @property
    def canvas_widgets(self) -> list[CanvasWidget]:
        """The canvases on the screen."""
        if not self.screen_stack:
            return []
        return list(self.screen_stack[0].query(CanvasWidget))

    def compose(self) -> Any:
        # Textual makes every new task of this loop run at once.  Cellier's
        # tasks, and those of the prompt, are written for the usual way.
        asyncio.get_running_loop().set_task_factory(self._task_factory)
        try:
            root = self._build()
        except Exception as error:
            self.error = error  # Textual hides a TypeError in one of its own
            raise
        yield root
        with Horizontal(id="bar"):
            yield Static(HINTS, id="status", markup=False)
            yield CloseButton("\u2715 Close", id="close", compact=True)

    def on_mount(self) -> None:
        if self.link.size()[1] < NARROW_COLUMNS:
            self.action_toggle_side_docks()
        for widget in self.canvas_widgets[:1]:
            widget.focus()
        self.set_interval(LOOK_S, self._look)
        if self.link.tmux is not None:
            if not self.link.tmux.has_mouse():
                self.notify(
                    "tmux's mouse is off. To use it here: tmux set -g mouse on",
                    timeout=10,
                    markup=False,
                )
            self.run_worker(self._watch_clients(), exit_on_error=False)
        self.started.set()

    def check_size(self) -> None:
        """Lay out again if the terminal has another size."""
        if isinstance(self._driver, TerminalDriver) and self.is_running:
            self._driver.check_size()

    def on_cell(self, width: int, height: int) -> None:
        """The terminal told the size of its cells."""
        if (width, height) != self.link.cell:
            self.link.cell = width, height
            for widget in self.canvas_widgets:
                widget.on_resize()

    def resume(self) -> None:
        """The process was stopped and goes on: the terminal may be changed."""
        if isinstance(self._driver, TerminalDriver) and self.is_running:
            self._driver.set_modes()
            self.action_redraw()

    def _look(self) -> None:
        if self.link.lost:
            self.on_lost()
            return
        self.check_size()
        now = time.monotonic()
        if now - self._looked_at > PAUSE_S:
            self._send_pictures_again()
        self._looked_at = now
        waiting = any(w.canvas.traffic.waiting for w in self.canvas_widgets)
        text = "waiting for the terminal" if waiting else HINTS
        # None while the app closes: its widgets go before its timers.
        for status in self.query("#status").results(Static):
            if status.content != text:
                status.update(text)

    async def _watch_clients(self) -> None:
        """Tmux keeps the text, but pictures live in the terminal: tell a new one."""
        known = None
        while self.link.tmux is not None:
            with suppress(RuntimeError):  # the session is going away
                clients = await asyncio.to_thread(self.link.tmux.clients)
                pids = {client.pid for client in clients}
                if known is not None and pids - known:
                    for widget in self.canvas_widgets:
                        widget.on_resize()  # its cells may have another size
                known = pids
            await asyncio.sleep(CLIENTS_S)

    def _send_pictures_again(self) -> None:
        for widget in self.canvas_widgets:
            widget.canvas.send_again()

    def on_app_focus(self) -> None:
        # While it was hidden the terminal may have lost the pictures.
        self._send_pictures_again()

    # -- keys --------------------------------------------------------------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close":
            self._close()

    def action_close_viewer(self) -> None:
        self._close()

    def action_interrupt(self) -> None:
        self.interrupted = True
        self._close()

    def action_fit(self) -> None:
        try:
            self._fit()
        except Exception as error:
            self.report(error)

    def action_toggle_side_docks(self) -> None:
        docks = self.query(f".{SIDE_DOCK_CLASS}")
        show = not any(dock.display for dock in docks)
        for dock in docks:
            dock.display = show
        if not show:
            self.action_leave()

    def action_toggle_dims(self) -> None:
        for button in self.query(f".{TOGGLE_CLASS}").results(ButtonRow):
            button.action_press()

    def action_redraw(self) -> None:
        self.screen.refresh()
        self._send_pictures_again()

    def action_leave(self) -> None:
        for widget in self.canvas_widgets[:1]:
            widget.focus()
