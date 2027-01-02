"""The terminal a viewer is drawn on: what it can do, and how to write to it.

The terminal itself is asked, at startup, and only its answers count.
Environment variables do not: ssh passes them on and a terminal started from
another inherits them, so they often describe a different one.
"""

from __future__ import annotations

import fcntl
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
from cellier.gui.terminal._kitty import question, shared_memory_parts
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
_NAME = re.compile(r"\x1bP>\|([^\x1b]*)")
_CELL = re.compile(r"\x1b\[6;(\d+);(\d+)t")
_COLOR = re.compile(
    r"\x1b\](?:4;(\d+)|(10|11));rgb:([0-9a-f]+)/([0-9a-f]+)/([0-9a-f]+)", re.I
)
_LAST_ANSWER = re.compile(r"\x1b\[\?[\d;]*c")
# The sixteen colors, the text and the background, the name, the size of a
# cell, and one that every terminal answers.
_QUESTION_TEXT = (
    "".join(f"\x1b]4;{number};?\x1b\\" for number in range(16))
    + "\x1b]10;?\x1b\\\x1b]11;?\x1b\\\x1b[>0q\x1b[16t\x1b[c"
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
    """

    name: str
    pictures: bool
    shared_memory: bool
    colors: Mapping[str, str]
    cell: tuple[int, int] | None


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
    layer : {"under", "above"}
        Whether pictures lie under the text or above it.
    """

    transport: Transport
    pixel_ratio: float
    in_flight: int
    layer: Literal["under", "above"]


class PictureNumbers(NamedTuple):
    """The numbers that one canvas uses on a terminal."""

    pictures: tuple[int, ...]
    question: int


def choose_settings(
    answers: Answers,
    *,
    transport: TransportName | None = None,
    pixel_ratio: float | None = None,
    in_flight: int | None = None,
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

    Returns
    -------
    LinkSettings
        The settings; they do not change while a viewer runs.

    Raises
    ------
    ValueError
        If an argument is out of range.
    """
    above = answers.name.startswith("xterm.js")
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
        layer="above" if above else "under",
    )


def parse_answers(reply: str, *, pictures: bool, shared_memory: bool) -> Answers:
    """Read a terminal's *reply* to the questions."""
    name = _NAME.search(reply)
    cell = _CELL.search(reply)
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
    )


class TerminalLink:
    """A terminal device, opened for a viewer.

    It is a file for Textual's writer thread: `write`, `flush`, `fileno`.

    Parameters
    ----------
    device : str
        Path of the terminal device, such as ``os.ttyname(0)``.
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
        try:
            self.answers = self._ask()
            self._check_pictures()
            self.settings = choose_settings(
                self.answers,
                transport=transport,
                pixel_ratio=pixel_ratio,
                in_flight=in_flight,
            )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close the device; the terminal itself stays as it is."""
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
        return "".join(commands)

    # -- size --------------------------------------------------------------------

    def size(self) -> tuple[int, int, int, int]:
        """Rows, columns, and the width and height of a cell in pixels."""
        packed = fcntl.ioctl(self._fd, termios.TIOCGWINSZ, b"\0" * 8)
        rows, columns, width, height = struct.unpack("HHHH", packed)
        if columns and rows and width >= columns and height >= rows:
            return rows, columns, width // columns, height // rows
        # Not every terminal tells its size in pixels this way, and ssh does
        # not always pass it on.
        return rows, columns, *(self.answers.cell or (10, 20))

    # -- pictures ----------------------------------------------------------------

    def claim_numbers(self, on_answer: Callable[[int, str], None]) -> PictureNumbers:
        """Give a canvas picture numbers of its own on this terminal.

        Parameters
        ----------
        on_answer : Callable[[int, str], None]
            Called with the number and the message of each answer to them.
        """
        taken = {numbers.pictures[0] for numbers in self._owners}
        first = 1
        while first in taken:
            first += NUMBERS_PER_CANVAS
        numbers = PictureNumbers(
            tuple(range(first, first + NUMBERS_PER_CANVAS)), _QUESTIONS + first
        )
        self._owners[numbers] = on_answer
        return numbers

    def release_numbers(self, numbers: PictureNumbers) -> None:
        """Take a canvas's numbers back; answers to them are dropped."""
        self._owners.pop(numbers, None)

    def on_answer(self, number: int, message: str) -> None:
        """Hand the terminal's answer to the canvas that waits for it."""
        for numbers, callback in self._owners.items():
            if number == numbers.question or number in numbers.pictures:
                callback(number, message)
                return

    # -- asking ------------------------------------------------------------------

    def _check_pictures(self) -> None:
        if self.answers.pictures:
            return
        name = self.answers.name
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
        can_show = f"\x1b_Gi={_QUESTIONS};OK\x1b\\"
        questions = self.graphics([*memory, question(_QUESTIONS)]) + _QUESTION_TEXT
        saved = termios.tcgetattr(self._fd)
        reply, deadline = "", time.monotonic() + ASK_TIMEOUT_S
        try:
            ttymod.setraw(self._fd)
            self.write(questions)
            while not _LAST_ANSWER.search(reply):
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
