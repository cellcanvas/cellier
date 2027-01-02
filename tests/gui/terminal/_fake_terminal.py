"""A terminal that takes pictures, answers them, and can misbehave.

It checks what it is sent against Kitty's protocol, keeps the pictures as a
terminal would, and answers now, later or not at all.
"""

from __future__ import annotations

import _posixshmem
import base64
import io
import math
import mmap
import os
import re

import numpy as np
from PIL import Image

from cellier.gui.terminal._canvas import Place
from cellier.gui.terminal._link import Answers, TerminalLink, choose_settings

_COMMAND = re.compile(r"\x1b_G([^;\x1b]*)(?:;([^\x1b]*))?\x1b\\")
_AT = re.compile(r"\x1b\[(\d+);(\d+)H\Z")

GHOSTTY = Answers("ghostty 1.4.0", True, True, {}, (10, 20))
GHOSTTY_OVER_SSH = GHOSTTY._replace(shared_memory=False)
VSCODE = Answers("xterm.js(5.6.0)", True, False, {}, (10, 20))


class FakeTerminal:
    """What is written to it, understood.

    Parameters
    ----------
    answers : bool
        Whether it answers by itself.  If not, `answer` does.
    """

    def __init__(self, *, answers: bool = True) -> None:
        self.answers = answers
        self.link: FakeLink | None = None
        #: What it says to each picture.
        self.message = "OK"
        #: Number -> (keys, RGBA array): the pictures that it holds.
        self.pictures: dict[int, tuple[dict, np.ndarray]] = {}
        #: Every picture in the order in which it came.
        self.received: list[tuple[dict, np.ndarray]] = []
        self.questions = 0
        self.waiting: list[tuple[int, str]] = []
        self._open: tuple[dict, str] | None = None

    def write(self, text: str) -> None:
        at = None
        end = 0
        for match in _COMMAND.finditer(text):
            if place := _AT.search(text[end : match.start()]):
                at = int(place[1]), int(place[2])
            end = match.end()
            keys = dict(key.split("=") for key in match[1].split(",") if key)
            payload = match[2] or ""
            assert len(payload) <= 4096, "a command with too much text"
            self._take(keys, payload, at)

    def _take(self, keys: dict, payload: str, at) -> None:
        if self._open is not None:
            first, text = self._open
            assert set(keys) <= {"m", "q"}, "a command inside a picture"
            keys, payload = {**first, "m": keys["m"]}, text + payload
        if keys.get("m") == "1":
            self._open = keys, payload
            return
        self._open = None
        if keys["a"] == "d":
            if keys["d"] == "I":
                self.pictures.pop(int(keys["i"]), None)
            return
        number = int(keys["i"])
        if keys["a"] == "q":
            self.questions += 1
            self._say(number, "OK")
            return
        # It removes shared memory as it reads it, so not that of a refused one.
        refused = self.message != "OK"
        picture = np.zeros(0) if refused else self._decode(keys, payload)
        keys["at"] = at
        self.received.append((keys, picture))
        if self.message == "OK":
            self.pictures[number] = keys, picture
        self._say(number, self.message)

    def _decode(self, keys: dict, payload: str) -> np.ndarray:
        data = base64.b64decode(payload, validate=True)
        if keys["t"] == "s":
            name = data.decode()
            fd = _posixshmem.shm_open(name, os.O_RDWR, mode=0o600)
            shape = int(keys["v"]), int(keys["s"]), 4
            with mmap.mmap(fd, int(np.prod(shape))) as block:
                picture = np.frombuffer(block[:], np.uint8).reshape(shape)
            os.close(fd)
            _posixshmem.shm_unlink(name)
            return picture
        assert keys["f"] == "100"
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))

    def _say(self, number: int, message: str) -> None:
        self.waiting.append((number, message))
        if self.answers:
            self.answer()

    def answer(self, count: int | None = None) -> None:
        """Answer the oldest *count* things, or all."""
        count = len(self.waiting) if count is None else count
        now, self.waiting = self.waiting[:count], self.waiting[count:]
        for number, message in now:
            # Later, as input arrives later than output is written.
            self.link.loop.call_soon(self.link.on_answer, number, message)

    @property
    def last(self) -> np.ndarray:
        return self.received[-1][1]


class FakeLink(TerminalLink):
    """A link to a `FakeTerminal`, without a device."""

    def __init__(self, terminal: FakeTerminal, answers: Answers, loop, **options):
        self.terminal, self.answers, self.loop = terminal, answers, loop
        terminal.link = self
        self.lost = False
        self._owners = {}
        self.tmux = None
        self.settings = choose_settings(answers, **options)
        self.cell = 10, 20
        self._last_window, self._resized_at = self.window(), -math.inf

    def window(self) -> tuple[int, int, int, int]:
        rows, columns, width, height = self.size()
        return rows, columns, columns * width, rows * height

    def size(self) -> tuple[int, int, int, int]:
        return 24, 80, *self.cell

    def write(self, text: str) -> None:
        self.terminal.write(text)

    def close(self) -> None: ...


_PLACE = Place(1, 1, 12, 6)


class FakeSurface:
    """Some cells of a `FakeTerminal`."""

    def __init__(self, link: FakeLink, place: Place = _PLACE) -> None:
        self.link, self.at = link, place
        self.repainted = 0
        self.in_front: list[tuple[float, float, float, float]] = []

    def place(self) -> Place:
        return self.at

    def repaint(self) -> None:
        self.repainted += 1

    def covered(self) -> list[tuple[float, float, float, float]]:
        return self.in_front

    def write(self, text: str) -> None:
        self.link.write(text)
