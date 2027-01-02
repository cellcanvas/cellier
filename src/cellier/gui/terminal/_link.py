"""The terminal a viewer is drawn on: what it can do, and how to write to it.

The terminal itself is asked, at startup, and only its answers count.
Environment variables do not: ssh passes them on and a terminal started from
another inherits them, so they often describe a different one.
"""

from __future__ import annotations

import fcntl
import math
import os
import re
import select
import stat
import struct
import termios
import time
import tty as ttymod
from typing import TYPE_CHECKING, Literal, NamedTuple

from cellier.gui.terminal import _shared_memory
from cellier.gui.terminal._kitty import (
    ASK_CELL,
    CELL_ANSWER,
    question,
    shared_memory_parts,
)
from cellier.gui.terminal._tmux import TmuxPane
from cellier.gui.terminal._transport import SharedMemoryTransport, TextTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from cellier.gui.terminal._transport import Transport

TransportName = Literal["shared_memory", "text"]
"""How pictures travel; see ``cellier.gui.terminal._transport``."""

#: Pictures of a canvas: the one that is shown, and as many as can be on their
#: way.  A picture sent as text has many parts, and Ghostty removes the old one
#: of its number with the first, so each takes the next number.
MOST_ON_THEIR_WAY = 3
NUMBERS_PER_CANVAS = MOST_ON_THEIR_WAY + 1

#: How long the terminal may take to answer the first questions, over ssh too.
ASK_TIMEOUT_S = 3.0
#: A terminal that takes nothing for this long is gone.
WRITE_TIMEOUT_S = 10.0

_QUESTIONS = 1_000_000  # the numbers of questions start here
_TRY_MEMORY = 999_999  # the number of the shared memory test
_MOST_IN_TMUX = 15  # canvases
_NAME = re.compile(r"\x1bP>\|([^\x1b]*)")
_COLOR = re.compile(
    r"\x1b\](?:4;(\d+)|(10|11));rgb:([0-9a-f]+)/([0-9a-f]+)/([0-9a-f]+)", re.I
)
# 1 and 2 are on and off; 0 is a mode that the terminal does not know.
_MOUSE_IN_PIXELS = re.compile(r"\x1b\[\?1016;[12]\$y")
_LAST_ANSWER = re.compile(r"\x1b\[\?[\d;]*c")
# The sixteen colors, the text and the background, the name, the size of a
# cell, the mouse in pixels, and one that every terminal answers.
_QUESTION_TEXT = (
    "".join(f"\x1b]4;{number};?\x1b\\" for number in range(16))
    + "\x1b]10;?\x1b\\\x1b]11;?\x1b\\\x1b[>0q"
    + ASK_CELL
    + "\x1b[?1016$p\x1b[c"
)


class Answers(NamedTuple):
    """What a terminal says about itself.

    Parameters
    ----------
    name : str
        Its name and version, or ``"unknown"``.
    pictures : bool
        Whether it can show pictures.
    shared_memory : bool
        Whether it could open a block of shared memory made here, so whether
        it runs on this machine.
    colors : Mapping[str, str]
        ``#rrggbb`` by ``"foreground"``, ``"background"`` and ``"0"`` to
        ``"15"``.  Colors that it did not tell are missing.
    cell : tuple[int, int] or None
        Width and height of a cell in pixels, if it told.
    mouse_in_pixels : bool
        Whether it can tell the position of the mouse in pixels, and not only
        in whole cells.
    """

    name: str
    pictures: bool
    shared_memory: bool
    colors: Mapping[str, str]
    cell: tuple[int, int] | None
    mouse_in_pixels: bool = False


class LinkSettings(NamedTuple):
    """How pictures are drawn for a terminal and sent to it.

    Parameters
    ----------
    transport : Transport
        Shared memory, or text.
    pixel_ratio : float
        Pixels per logical point at rest.
    in_flight : int
        Pictures that may be on their way, unanswered, at a time.
    layer : {"under", "above", "cells"}
        Whether pictures lie under the text or above it, or are shown by
        placeholder cells, as inside tmux.
    """

    transport: Transport
    pixel_ratio: float
    in_flight: int
    layer: Literal["under", "above", "cells"]


class PictureNumbers(NamedTuple):
    """The numbers that one canvas uses on a terminal.

    Parameters
    ----------
    pictures : tuple of int
        For its pictures, in turn.
    question : int
        For asking whether the terminal is there.
    answers : tuple of int
        For the question that follows a picture inside tmux, where the picture
        itself gets no answer.  Empty elsewhere.
    """

    pictures: tuple[int, ...]
    question: int
    answers: tuple[int, ...] = ()


def choose_settings(
    answers: Answers,
    *,
    transport: TransportName | None = None,
    pixel_ratio: float | None = None,
    in_flight: int | None = None,
    in_tmux: bool = False,
) -> LinkSettings:
    """Pick the settings that were measured to work best, or the given ones.

    Parameters
    ----------
    answers : Answers
        What the terminal said.
    transport : {"shared_memory", "text"} or None
        How pictures travel.  ``None`` is shared memory where it works.
    pixel_ratio : float or None
        Pixels per logical point at rest.  ``None`` is 1 in VS Code, which
        shows no more, and 2 elsewhere.
    in_flight : int or None
        Pictures on their way at a time, 1 to 3.  ``None`` is 1 with shared
        memory, where a second one would only be older, and 3 as text, where
        others can be drawn and encoded while one travels.
    in_tmux : bool
        Whether tmux is between here and the terminal.

    Returns
    -------
    LinkSettings
        The settings; they do not change while a viewer runs.

    Raises
    ------
    ValueError
        If an argument is out of range.
    """
    above = answers.name.startswith("xterm.js") and not in_tmux
    if transport is None:
        # VS Code's terminal is a page in a browser: it reads no shared memory.
        transport = "shared_memory" if answers.shared_memory else "text"
    if transport not in ("shared_memory", "text"):
        raise ValueError(
            f"transport must be 'shared_memory' or 'text', got {transport!r}."
        )
    if pixel_ratio is None:
        pixel_ratio = 1.0 if above else 2.0
    if not pixel_ratio > 0:
        raise ValueError(f"pixel_ratio must be above 0, got {pixel_ratio}.")
    if in_flight is None:
        in_flight = 1 if transport == "shared_memory" else MOST_ON_THEIR_WAY
    if not 1 <= in_flight <= MOST_ON_THEIR_WAY:
        raise ValueError(
            f"in_flight must be 1 to {MOST_ON_THEIR_WAY}, got {in_flight}."
        )
    return LinkSettings(
        transport=(
            SharedMemoryTransport() if transport == "shared_memory" else TextTransport()
        ),
        pixel_ratio=float(pixel_ratio),
        in_flight=in_flight,
        layer="cells" if in_tmux else "above" if above else "under",
    )


def parse_answers(reply: str, *, pictures: bool, shared_memory: bool) -> Answers:
    """Read a terminal's *reply* to the questions."""
    name = _NAME.search(reply)
    cell = CELL_ANSWER.search(reply)
    names = {"10": "foreground", "11": "background"}
    colors = {}
    for number, which, *channels in _COLOR.findall(reply):
        # A channel has one to four digits, scaled to its own maximum.
        rgb = (round(int(c, 16) * 255 / (16 ** len(c) - 1)) for c in channels)
        colors[number or names[which]] = "#{:02x}{:02x}{:02x}".format(*rgb)
    return Answers(
        name=name[1] if name else "unknown",
        pictures=pictures,
        shared_memory=shared_memory,
        colors=colors,
        cell=(int(cell[2]), int(cell[1])) if cell else None,
        mouse_in_pixels=_MOUSE_IN_PIXELS.search(reply) is not None,
    )


def _cell_side(pixels: int, count: int, told: int) -> int:
    """A side of a cell, where *count* of them are in *pixels*.

    The pixels may include an edge too narrow for another cell, as in Ghostty:
    32 rows of 34 and an edge of 32 look like 32 rows of 35.  So what the
    terminal *told* counts, unless it cannot be: then the cell has changed, and
    the new one is not told yet.
    """
    return told if 0 <= pixels - count * told < 2 * told else pixels // count


class TerminalLink:
    """A terminal device, opened for a viewer.

    It is a file for Textual's writer thread: `write`, `flush`, `fileno`.

    Parameters
    ----------
    device : str
        Path of the terminal device, such as ``os.ttyname(0)``.
    tmux : TmuxPane or None
        The tmux pane that it is.  ``None`` looks for one in the tmux that this
        process runs in.
    **options
        Passed to `choose_settings`.

    Raises
    ------
    RuntimeError
        If *device* is not a terminal of this user, or cannot show pictures.
    """

    def __init__(
        self,
        device: str,
        *,
        tmux: TmuxPane | None = None,
        transport: TransportName | None = None,
        pixel_ratio: float | None = None,
        in_flight: int | None = None,
    ) -> None:
        info = os.stat(device)
        if not stat.S_ISCHR(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError(f"{device} is not a terminal of yours.")
        self.device = device
        # O_NOCTTY: Ctrl+C and hangups there must not reach this process.
        self._fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        #: The terminal is gone; nothing is written to it any more.
        self.lost = False
        self._owners: dict[PictureNumbers, Callable[[int, str], None]] = {}
        #: The tmux pane that this terminal is, if it is one.
        self.tmux = TmuxPane.around(device) if tmux is None else tmux
        try:
            if self.tmux is not None:
                self.tmux.open()
                self.tmux.route([self._first_question])
            self.answers = self._ask()
            #: Width and height of a cell, as the terminal told last.
            self.cell = self.answers.cell
            self._last_window, self._resized_at = self.window(), -math.inf
            self._check_tmux()
            self._check_pictures()
            self.settings = choose_settings(
                self.answers,
                transport=transport,
                pixel_ratio=pixel_ratio,
                in_flight=in_flight,
                in_tmux=self.tmux is not None,
            )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close the device; the terminal itself stays as it is."""
        if self.tmux is not None:
            self.tmux.close()
            self.tmux = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    # -- writing -----------------------------------------------------------------

    def write(self, text: str) -> None:
        """Write *text*, waiting for a slow terminal.  Never raises."""
        data = memoryview(text.encode())
        while data and not self.lost:
            try:
                data = data[os.write(self._fd, data) :]
            except BlockingIOError:
                if not select.select([], [self._fd], [], WRITE_TIMEOUT_S)[1]:
                    self.lost = True
            except OSError:
                self.lost = True

    def flush(self) -> None:
        """Do nothing: `write` keeps nothing back."""

    def fileno(self) -> int:
        """The open device."""
        return self._fd

    def graphics(self, commands: list[str]) -> str:
        """Turn picture commands into what has to be written here."""
        return "".join(commands) if self.tmux is None else self.tmux.wrap(commands)

    # -- size --------------------------------------------------------------------

    def size(self) -> tuple[int, int, int, int]:
        """Rows, columns, and the width and height of a cell in pixels."""
        rows, columns, width, height = self.window()
        if columns and rows and width >= columns and height >= rows:
            told = self.cell or (0, 0)
            return (
                rows,
                columns,
                _cell_side(width, columns, told[0]),
                _cell_side(height, rows, told[1]),
            )
        # Not every terminal tells its size in pixels this way, and ssh does
        # not always pass it on.
        return rows, columns, *(self.cell or (10, 20))

    def window(self) -> tuple[int, int, int, int]:
        """Rows, columns, and the width and height of the window in pixels."""
        packed = fcntl.ioctl(self._fd, termios.TIOCGWINSZ, b"\0" * 8)
        return struct.unpack("HHHH", packed)

    def unchanged_for(self) -> float:
        """Seconds since the window was first seen with its present size."""
        now = time.monotonic()
        if (window := self.window()) != self._last_window:
            self._last_window, self._resized_at = window, now
        return now - self._resized_at

    # -- pictures ----------------------------------------------------------------

    def claim_numbers(self, on_answer: Callable[[int, str], None]) -> PictureNumbers:
        """Give a canvas picture numbers of its own on this terminal.

        Parameters
        ----------
        on_answer : Callable[[int, str], None]
            Called with the number and the message of each answer to them.
        """
        canvas = 0
        while (numbers := self._numbers_of(canvas)) in self._owners:
            canvas += 1
        if self.tmux is not None:
            self.tmux.route([*numbers.answers, numbers.question])
        self._owners[numbers] = on_answer
        return numbers

    def _numbers_of(self, canvas: int) -> PictureNumbers:
        at = range(NUMBERS_PER_CANVAS)
        if self.tmux is None:
            first = 1 + canvas * NUMBERS_PER_CANVAS
            return PictureNumbers(tuple(first + i for i in at), _QUESTIONS + first)
        if canvas >= _MOST_IN_TMUX:
            raise RuntimeError(f"Inside tmux a viewer has at most {canvas} canvases.")
        *answers, there = (self.tmux.answer_number(canvas, i) for i in at)
        pictures = tuple(self.tmux.number(canvas, i) for i in at)
        return PictureNumbers(pictures, there, tuple(answers))

    def release_numbers(self, numbers: PictureNumbers) -> None:
        """Take a canvas's numbers back; answers to them are dropped."""
        self._owners.pop(numbers, None)
        if self.tmux is not None:
            self.tmux.unroute([*numbers.answers, numbers.question])

    def on_answer(self, number: int, message: str) -> None:
        """Hand the terminal's answer to the canvas that waits for it."""
        for numbers, callback in self._owners.items():
            mine = (numbers.question, *numbers.pictures, *numbers.answers)
            if number in mine:
                callback(number, message)
                return

    # -- asking ------------------------------------------------------------------

    @property
    def _first_question(self) -> int:
        """The number of the question whose answer says that pictures work."""
        if self.tmux is None:
            return _QUESTIONS
        return self.tmux.answer_number(_MOST_IN_TMUX, 3)

    def _check_tmux(self) -> None:
        """Refuse where pictures cannot get through tmux, and say why."""
        if self.tmux is None:
            if self.answers.name.startswith("tmux"):
                # Only the server that it runs in can send the answers back.
                raise RuntimeError(
                    "This terminal is tmux, but tmux cannot be reached from here; "
                    "most likely it runs on the machine that you came from. Start "
                    "the viewer outside that tmux, or run tmux on this machine."
                )
            return
        clients = self.tmux.clients()
        if any(client.kind.startswith("xterm.js") for client in clients):
            raise RuntimeError(
                "The viewer cannot draw inside tmux in VS Code's terminal, which has "
                "no placeholder cells for pictures. Start it outside tmux."
            )
        # The color of a cell names its picture, so it must arrive unchanged.
        if not all("RGB" in client.features for client in clients):
            raise RuntimeError(
                "tmux does not send true color to this terminal. Run this, then "
                "detach and attach again: tmux set -as terminal-features ',*:RGB'"
            )

    def _check_pictures(self) -> None:
        if self.answers.pictures:
            return
        name = self.answers.name
        if self.tmux is not None:
            around = " and ".join(
                client.kind or client.name for client in self.tmux.clients()
            )
            raise RuntimeError(
                f"No pictures get through {name} to the terminal around it "
                f"({around or 'none is attached'}). It takes tmux 3.4 or newer, in "
                "Ghostty."
            )
        if name.startswith("xterm.js"):
            raise RuntimeError(
                "This terminal shows no pictures. In VS Code turn on the setting "
                "terminal.integrated.enableImages and open a new terminal."
            )
        raise RuntimeError(
            f"This terminal ({name}) shows no pictures. Use Ghostty, or VS Code's "
            "terminal with terminal.integrated.enableImages turned on."
        )

    def _ask(self) -> Answers:
        """Ask the terminal about itself, before anybody else reads from it."""
        block = _shared_memory.create(4, lambda memory: None)
        # No answer to this one: a terminal that could read the block has
        # removed it.
        memory = shared_memory_parts(block, 1, 1).commands(f"a=q,i={_TRY_MEMORY},q=2")
        can_show = f"\x1b_Gi={self._first_question};OK\x1b\\"
        questions = self.graphics([*memory, question(self._first_question)])
        questions += _QUESTION_TEXT
        saved = termios.tcgetattr(self._fd)
        reply, deadline = "", time.monotonic() + ASK_TIMEOUT_S
        try:
            ttymod.setraw(self._fd)
            self.write(questions)
            # tmux answers the last question itself, before the picture's answer
            # has come back from the terminal around it.
            while not _LAST_ANSWER.search(reply) or (
                self.tmux is not None and can_show not in reply
            ):
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([self._fd], [], [], left)[0]:
                    break
                try:
                    reply += os.read(self._fd, 4096).decode("latin-1")
                except BlockingIOError:
                    continue
                except OSError:
                    self.lost = True
                    break
        finally:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, saved)
            was_read = not _shared_memory.remove(block)
        pictures = can_show in reply
        return parse_answers(
            reply, pictures=pictures, shared_memory=pictures and was_read
        )
