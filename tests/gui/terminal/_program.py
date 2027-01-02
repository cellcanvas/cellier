"""Programs run in a real terminal device, with this test as the terminal.

`OuterTerminal` answers Kitty's commands as Ghostty or VS Code does, keeps the
pictures, types and moves the mouse.
"""

from __future__ import annotations

import _posixshmem
import base64
import fcntl
import math
import mmap
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from contextlib import suppress
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_COMMAND = re.compile(rb"\x1b_G([^;\x1b]*)(?:;([^\x1b]*))?\x1b\\")
_ENVELOPE = re.compile(rb"\x1bPtmux;((?:[^\x1b]|\x1b\x1b)*)\x1b\\")


def _own_terminal() -> None:
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    # A job in the background ignores it, and its children with it.
    signal.signal(signal.SIGINT, signal.SIG_DFL)


class OuterTerminal:
    """Starts *argv* in a terminal device and plays the terminal."""

    def __init__(
        self,
        argv: list[str],
        *,
        rows: int = 30,
        columns: int = 100,
        cell: tuple[int, int] = (10, 20),
        edge: tuple[int, int] = (0, 0),
        name: str = "ghostty 1.4.0",
        reads_memory: bool = True,
        env: dict | None = None,
    ) -> None:
        self.rows, self.columns, self.cell = rows, columns, cell
        #: Pixels right of and below the cells, which its size includes.
        self.edge = edge
        self.name, self.reads_memory = name, reads_memory
        self.master, slave = pty.openpty()
        self.resize(rows, columns)
        self.raw = b""
        #: Seconds that an answer to a picture takes.
        self.delay = 0.0
        #: (time, keys, data) of every picture that was shown.
        self.pictures: list[tuple[float, dict, bytes]] = []
        self.broken: list[str] = []
        self._rest = b""
        self._open: tuple[dict, bytes] | None = None
        self.process = subprocess.Popen(
            argv,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
            env={**os.environ, "TERM": "xterm-256color", **(env or {})},
            preexec_fn=_own_terminal,
        )
        # Kept open, to read the modes at the end.
        self.slave = slave
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def resize(self, rows: int, columns: int) -> None:
        self.rows, self.columns = rows, columns
        width = columns * self.cell[0] + self.edge[0]
        height = rows * self.cell[1] + self.edge[1]
        packed = struct.pack("HHHH", rows, columns, width, height)
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, packed)

    def type(self, text: str) -> None:
        os.write(self.master, text.encode())

    def mouse(self, code: int, column: float, row: float, press: bool = True) -> None:
        """Report the mouse, in pixels if the program asked for that."""
        if b"\x1b[?1016h" in self.raw:
            x = math.floor(column * self.cell[0] + 1e-6) + 1
            y = math.floor(row * self.cell[1] + 1e-6) + 1
        else:
            x, y = int(column) + 1, int(row) + 1
        self.type(f"\x1b[<{code};{x};{y}{'M' if press else 'm'}")

    def drag(self, points, pause: float = 0.02) -> None:
        for at, point in enumerate(points):
            self.mouse(32 if at else 0, *point)
            time.sleep(pause)
        self.mouse(0, *points[-1], press=False)

    @property
    def text(self) -> str:
        """Everything printed, without pictures and escape sequences."""
        text = _ENVELOPE.sub(b"", _COMMAND.sub(b"", self.raw))
        return re.sub(rb"\x1b(\[[^a-zA-Z]*[a-zA-Z]|.)", b"", text).decode(
            errors="replace"
        )

    # -- the terminal ------------------------------------------------------------

    def _serve(self) -> None:
        while not self._stop:
            if not select.select([self.master], [], [], 0.05)[0]:
                continue
            try:
                data = os.read(self.master, 1 << 20)
            except OSError:
                return
            self.raw += data
            self._understand(data)

    def _understand(self, data: bytes) -> None:
        data = self._rest + data
        # What goes on in the next piece waits for it: a whole command, or the
        # first bytes of anything.
        cut = max(data.rfind(b"\x1b_G"), data.rfind(b"\x1bPtmux;"))
        if cut < 0 or b"\x1b\\" in data[cut:]:
            start = re.search(rb"\x1b(_|\[[0-9;?>]*|P[tmux;]*)?\Z", data[-16:])
            cut = len(data) - len(start[0]) if start else len(data)
        data, self._rest = data[:cut], data[cut:]
        for question, answer in (
            (b"\x1b[>0q", f"\x1bP>|{self.name}\x1b\\"),
            (b"\x1b[>q", f"\x1bP>|{self.name}\x1b\\"),  # how tmux asks
            (b"\x1b]10;?", "\x1b]10;rgb:ffff/ffff/ffff\x1b\\"),
            (b"\x1b]11;?", "\x1b]11;rgb:1010/1010/1818\x1b\\"),
            (b"\x1b[?1016$p", "\x1b[?1016;2$y"),
            (b"\x1b[6n", "\x1b[1;1R"),
            (b"\x1b[16t", f"\x1b[6;{self.cell[1]};{self.cell[0]}t"),
        ):
            if question in data:
                self.type(answer)
        for match in _COMMAND.finditer(data):
            keys = dict(key.split("=") for key in match[1].decode().split(",") if key)
            self._take(keys, match[2] or b"")
        if b"\x1b[c" in data:
            self.type("\x1b[?62;22c")

    def _take(self, keys: dict, payload: bytes) -> None:
        if self._open is not None:
            if set(keys) - {"m", "q"}:
                self.broken.append(f"{keys} inside a picture")
            first, text = self._open
            keys, payload = {**first, "m": keys.get("m", "0")}, text + payload
        if keys.get("m") == "1":
            self._open = keys, payload
            return
        self._open = None
        if keys.get("a") == "d":
            return
        number, message = keys["i"], "OK"
        if keys.get("t") == "s":
            message = self._read_memory(keys, payload)
        elif keys["a"] == "T":
            picture = base64.b64decode(payload)
            self.pictures.append((time.monotonic(), keys, picture))
        if keys.get("q") != "2":
            answer = f"\x1b_Gi={number};{message}\x1b\\"
            if self.delay:
                threading.Timer(self.delay, self.type, [answer]).start()
            else:
                self.type(answer)

    def _read_memory(self, keys: dict, payload: bytes) -> str:
        if not self.reads_memory:
            return "EBADF: no such memory"
        name = base64.b64decode(payload).decode()
        try:
            file = _posixshmem.shm_open(name, os.O_RDWR, mode=0o600)
        except FileNotFoundError:  # the program closed the viewer meanwhile
            return "ENOENT: no such memory"
        size = int(keys["v"]) * int(keys["s"]) * (4 if keys["f"] == "32" else 3)
        with mmap.mmap(file, size) as block:
            data = bytes(block[:size])
        os.close(file)
        with suppress(FileNotFoundError):  # as above
            _posixshmem.shm_unlink(name)
        if keys["a"] == "T":
            self.pictures.append((time.monotonic(), keys, data))
        return "OK"

    # -- waiting -----------------------------------------------------------------

    def settle(self, quiet: float = 0.7, limit: float = 15.0) -> bytes | None:
        """Wait until no picture comes for *quiet* seconds; return the last."""
        end = time.monotonic() + limit
        while time.monotonic() < end and self.process.poll() is None:
            if self.pictures and time.monotonic() - self.pictures[-1][0] > quiet:
                break
            time.sleep(0.02)
        return self.pictures[-1][2] if self.pictures else None

    def finish(self, limit: float = 10.0) -> int:
        """Wait for the program to end; return its exit code."""
        code = self.process.wait(limit)
        time.sleep(0.2)
        return code

    def hang_up(self) -> None:
        """Close the terminal, as its window would."""
        self._stop = True
        self._thread.join(2)
        for file in (self.slave, self.master):
            os.close(file)

    def close(self) -> None:
        """End the program, if it did not end by itself."""
        # While the thread still reads: a process does not go before its last
        # output is taken.
        if self.process.poll() is None:
            # macOS refuses it for a group whose programs have all ended.
            with suppress(PermissionError, ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(5)
        if not self._stop:
            self.hang_up()


def wait(condition, limit: float = 10.0) -> bool:
    """Wait for *condition*; return whether it came true."""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.03)
    return bool(condition())


def python(script: Path, *args: str) -> list[str]:
    return [sys.executable, str(script), *args]
