"""Textual's side of a terminal: input, modes and the writer thread."""

from __future__ import annotations

import os
import select
import termios
import threading
import tty as ttymod
from codecs import getincrementaldecoder
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from textual import _xterm_parser, events
from textual._xterm_parser import XTermParser
from textual.driver import Driver
from textual.drivers._writer_thread import WriterThread
from textual.drivers.linux_driver import LinuxDriver
from textual.geometry import Size

from cellier.gui.terminal._kitty import ASK_CELL, AnswerFilter

if TYPE_CHECKING:
    from cellier.gui.terminal._link import TerminalLink

#: How long the input thread waits at a time, and how long a cut off sequence
#: may take to complete.
_WAIT_S = 0.1


class TerminalDriver(LinuxDriver):
    """Textual's Linux driver on a terminal of our choice.

    The stock one reads the process's own terminal and replaces its signal
    handlers, which at an IPython prompt are the prompt's.  Owning the input
    loop also gives a place to take out the answers to pictures.

    It uses private parts of Textual, which is why its version is pinned.
    """

    def __init__(
        self,
        app: Any,
        *,
        debug: bool = False,
        mouse: bool = True,
        size: tuple[int, int] | None = None,
    ) -> None:
        self.link: TerminalLink = app.link
        # Textual reads LC_TERMINAL, which ssh passes on and which a Ghostty
        # started from iTerm inherits; it then turns the pixel mouse off.
        _xterm_parser.IS_ITERM = self.link.answers.name.startswith("iTerm")
        # Not LinuxDriver's: it sets signal handlers.
        Driver.__init__(self, app, debug=debug, mouse=mouse, size=size)
        self._file, self.fileno, self.input_tty = self.link, self.link.fileno(), True
        self.attrs_before = None
        self.exit_event = threading.Event()
        self._key_thread: threading.Thread | None = None
        self._writer_thread: WriterThread | None = None
        self._in_band_window_resize = self._mouse_pixels = False
        self._must_signal_resume = False
        # The window for which the terminal has told the size of a cell.
        self._window = self.link.window()

    @property
    def can_suspend(self) -> bool:
        """False: Ctrl+Z stops the process, and here others run in it."""
        return False

    @property
    def mouse_in_pixels(self) -> bool:
        """Whether the mouse comes in pixels, and not in whole cells."""
        return self._mouse_pixels

    def _get_terminal_size(self) -> tuple[int, int]:
        rows, columns, *_ = self.link.size()
        return columns, rows

    def check_size(self) -> None:
        """Tell the app when the terminal has another size than it thinks.

        No signal says so: that goes to the terminal's own process.
        """
        if (window := self.link.window()) != self._window:
            self._window = window
            self.write(ASK_CELL)  # its font may have another size now
        size = Size(*self._get_terminal_size())
        if size != self._app.size:
            self._app.post_message(events.Resize(size, size))

    def start_application_mode(self) -> None:
        self._writer_thread = WriterThread(self.link)
        self._writer_thread.start()
        self.attrs_before = termios.tcgetattr(self.fileno)
        size = Size(*self._get_terminal_size())
        self._app.post_message(events.Resize(size, size))
        self.set_modes()
        self._key_thread = threading.Thread(
            target=self._read_input, name="cellier-terminal-input", daemon=True
        )
        self._key_thread.start()
        self._request_terminal_sync_mode_support()
        self._query_in_band_window_resize()

    def set_modes(self) -> None:
        """Put the terminal in the state that the app needs."""
        modes = termios.tcgetattr(self.fileno)
        modes[ttymod.LFLAG] = self._patch_lflag(modes[ttymod.LFLAG])
        modes[ttymod.IFLAG] = self._patch_iflag(modes[ttymod.IFLAG])
        modes[ttymod.CC][termios.VMIN] = 1
        termios.tcsetattr(self.fileno, termios.TCSANOW, modes)
        # Another screen, no cursor, focus reports, unambiguous keys.
        self.write("\x1b[?1049h\x1b[?25l\x1b[?1004h\x1b[>1u")
        self._enable_mouse_support()
        if self._has_pixels:
            self.write("\x1b[?1016h")
            self._mouse_pixels = True
        self._disable_line_wrap()

    @property
    def _has_pixels(self) -> bool:
        """Textual asks for pixels only where the size is reported in-band too.

        VS Code does not do that, but it has the pixel mouse.  In tmux the
        pixels would be those of the whole window.
        """
        answers, layer = self.link.answers, self.link.settings.layer
        return answers.mouse_in_pixels and layer != "cells"

    def _read_input(self) -> None:
        def on_answer(number: int, message: str) -> None:
            with suppress(RuntimeError):  # the loop is closed
                self._loop.call_soon_threadsafe(self.link.on_answer, number, message)

        def on_cell(width: int, height: int) -> None:
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._app.on_cell, width, height)

        answers = AnswerFilter(on_answer, on_cell)
        parser = XTermParser(self._debug)
        decode = getincrementaldecoder("utf-8")("replace").decode
        while not self.exit_event.is_set():
            text = ""
            if select.select([self.fileno], [], [], _WAIT_S)[0]:
                try:
                    data = os.read(self.fileno, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    data = b""
                if not data:  # the terminal is gone
                    self.link.lost = True
                    self._loop.call_soon_threadsafe(self._app.on_lost)
                    return
                text = answers.feed(decode(data))
            elif answers.held:
                text = answers.release()  # the Escape key, mostly
            if text:
                if self._has_pixels:
                    rows, columns, width, height = self.link.size()
                    parser.mouse_pixels = True
                    parser.terminal_size = columns, rows
                    parser.terminal_pixel_size = columns * width, rows * height
                for event in parser.feed(text):
                    self.process_message(event)
            for event in parser.tick():
                self.process_message(event)

    def disable_input(self) -> None:
        if self.exit_event.is_set():
            return
        self._disable_mouse_support()
        if self._mouse_pixels:
            self.write("\x1b[?1016l")
        self.exit_event.set()
        if self._key_thread is not None:
            self._key_thread.join(timeout=1)
        # A cache of Textual's keeps the parser, and by its last key the app and
        # the viewer.  It is filled again as needed.
        XTermParser._parse_extended_key.cache_clear()
        # Mouse moves that were on their way would be typed at the shell.
        with suppress(termios.error):
            termios.tcflush(self.fileno, termios.TCIFLUSH)
