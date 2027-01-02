r"""Pictures in a terminal: the escape sequences, and the answers to them.

The protocol is Kitty's, which Ghostty and VS Code's terminal also speak:
https://sw.kovidgoyal.net/kitty/graphics-protocol/.  A command is
``ESC _G <keys> ; <base64> ESC \``.  A picture has a number, and the terminal
answers a picture with the number and ``OK`` or what was wrong.

Functions only; nothing here knows a terminal or a canvas.
"""

from __future__ import annotations

import base64
import io
import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import numpy as np

#: The protocol's limit for the text of one command; a multiple of 4.
PART = 4096

#: Colors of a picture that is about to change again.
MOVING_COLORS = 64

#: Stacking order of a picture that widgets with a background cover.
UNDER_BACKGROUNDS = -(2**30) - 1

_ANSWER = re.compile(r"\x1b_G([^;\x1b]*);([^\x1b]*)\x1b\\")
# The start of an answer that the end of a read cut off.  A lone escape counts
# too: Textual turns on a keyboard mode in which the Escape key arrives as a
# longer sequence.
_CUT_OFF = re.compile(r"\x1b(_(G[^\x1b]*\x1b?)?|\[(6(;\d*){0,2})?)?\Z")
#: Asks how many pixels a cell has, and the answer: height, then width.
ASK_CELL = "\x1b[16t"
CELL_ANSWER = re.compile(r"\x1b\[6;(\d+);(\d+)t")


class Parts(NamedTuple):
    """A picture as commands, without where it goes.

    Parameters
    ----------
    keys : str
        Keys of the first command that describe the data.
    payload : str
        The first command's base64 text.
    rest : list[str]
        The commands that continue it, complete.
    """

    keys: str
    payload: str
    rest: list[str]

    def commands(self, keys: str) -> list[str]:
        """The complete commands, with *keys* saying where the picture goes."""
        first = f"\x1b_G{keys},{self.keys};{self.payload}\x1b\\"
        return [first, *self.rest]


def delete(numbers: Iterable[int]) -> list[str]:
    """Commands that remove pictures and free their memory; not answered."""
    return [f"\x1b_Ga=d,d=I,i={number},q=2\x1b\\" for number in numbers]


def question(number: int) -> str:
    """A one-pixel picture that is checked and not kept: only its answer matters."""
    return f"\x1b_Gi={number},s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\"


def shared_memory_parts(name: str, width: int, height: int) -> Parts:
    """A picture whose RGBA bytes are in the shared memory block *name*."""
    path = base64.b64encode(f"/{name}".encode()).decode()
    return Parts(f"f=32,s={width},v={height},t=s", path, [])


def png_parts(png: bytes, *, quiet: bool = False) -> Parts:
    """A PNG sent as text, in as many commands as it takes.

    With *quiet* the continuing commands ask for no answer either, as the first
    one then must: some terminals answer the last command, not the first.
    """
    text = base64.b64encode(png).decode()
    pieces = [text[i : i + PART] for i in range(0, len(text), PART)]
    last = len(pieces) - 1
    silent = ",q=2" if quiet else ""
    return Parts(
        f"f=100,t=d,m={int(last > 0)}",
        pieces[0],
        [
            f"\x1b_Gm={int(at < last)}{silent};{piece}\x1b\\"
            for at, piece in enumerate(pieces[1:], start=1)
        ],
    )


def encode_png(frame: np.ndarray, *, exact: bool, holes: bool = False) -> bytes:
    """Encode an RGBA frame with all its colors, or quickly with 64.

    Parameters
    ----------
    frame : np.ndarray
        ``(height, width, 4)``, uint8.
    exact : bool
        Keep every color.  Otherwise at most `MOVING_COLORS`, which makes a
        quarter of the text or less.
    holes : bool
        Keep pixels of alpha 0 transparent.  Other alpha values are ignored.
    """
    import numpy as np
    from PIL import Image

    image = Image.fromarray(frame)
    empty = np.asarray(image.getchannel("A")) == 0 if holes else None
    options = {}
    if not (exact and holes):
        image = image.convert("RGB")  # here and not with numpy, which is slow at it
    if not exact:
        image = image.quantize(
            MOVING_COLORS - holes,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.NONE,
        )
        if empty is not None:
            palette = (image.getpalette() + [0] * 768)[:768]
            index = np.array(image)
            index[empty] = options["transparency"] = MOVING_COLORS - 1
            image = Image.fromarray(index, "P")
            image.putpalette(palette)
    out = io.BytesIO()
    image.save(out, "PNG", compress_level=1, **options)
    return out.getvalue()


def answer_number(keys: str) -> int | None:
    """The picture number in an answer's *keys*, or None without one."""
    for key in keys.split(","):
        name, _, value = key.partition("=")
        if name == "i" and value.isdigit():
            return int(value)
    return None


class AnswerFilter:
    """Takes answers out of a terminal's input and passes them on.

    What is left is for the program that reads keys and the mouse, which would
    take an answer for typing.

    Parameters
    ----------
    on_answer : Callable[[int, str], None]
        Called with the picture's number and the message, in order.
    on_cell : Callable[[int, int], None]
        Called with the width and the height of a cell in pixels.
    """

    def __init__(
        self,
        on_answer: Callable[[int, str], None],
        on_cell: Callable[[int, int], None],
    ) -> None:
        self._on_answer, self._on_cell = on_answer, on_cell
        #: The start of an answer whose rest has not arrived.
        self.held = ""

    def feed(self, text: str) -> str:
        """Return *text* without answers.  A cut off one is kept for next time."""
        text, self.held = self.held + text, ""
        for keys, message in _ANSWER.findall(text):
            number = answer_number(keys)
            if number is not None:
                self._on_answer(number, message)
        text = _ANSWER.sub("", text)
        for height, width in CELL_ANSWER.findall(text):
            self._on_cell(int(width), int(height))
        text = CELL_ANSWER.sub("", text)
        if cut_off := _CUT_OFF.search(text):
            text, self.held = text[: cut_off.start()], cut_off[0]
        return text

    def release(self) -> str:
        """Give up waiting: return what was kept, which was not an answer."""
        held, self.held = self.held, ""
        return held
