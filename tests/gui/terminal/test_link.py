"""What a terminal is asked, and what follows from its answers."""

from __future__ import annotations

import fcntl
import os
import pty
import re
import struct
import termios
import threading
import time

import numpy as np
import pytest

from cellier.gui.terminal import _link, _shared_memory
from cellier.gui.terminal._kitty import AnswerFilter, encode_png, png_parts
from cellier.gui.terminal._link import (
    Answers,
    TerminalLink,
    choose_settings,
    parse_answers,
)

REPLY = (
    "\x1b]4;6;rgb:1a/2b/3c\x1b\\"
    "\x1b]10;rgb:ffff/8080/0000\x1b\\\x1b]11;rgb:f/0/8\x07"
    "\x1bP>|ghostty 1.4.0\x1b\\\x1b[6;34;16t\x1b[?1016;2$y\x1b[?62;22c"
)


def test_parse_answers():
    answers = parse_answers(REPLY, pictures=True, shared_memory=False)
    assert answers == Answers(
        name="ghostty 1.4.0",
        pictures=True,
        shared_memory=False,
        colors={"6": "#1a2b3c", "foreground": "#ff8000", "background": "#ff0088"},
        cell=(16, 34),
        mouse_in_pixels=True,
    )


def test_a_terminal_that_says_little():
    answers = parse_answers("\x1b[?1c", pictures=False, shared_memory=False)
    assert answers == Answers("unknown", False, False, {}, None)


@pytest.mark.parametrize(
    ("name", "shared", "expected"),
    [
        ("ghostty 1.4.0", True, ("shared memory", 2.0, 1, "under")),
        ("ghostty 1.4.0", False, ("text", 2.0, 3, "under")),
        ("xterm.js(5.6.0-beta)", False, ("text", 1.0, 3, "above")),
    ],
)
def test_the_settings_follow_from_the_answers(name, shared, expected):
    settings = choose_settings(Answers(name, True, shared, {}, None))
    transport, *rest = settings
    assert (transport.name, *rest) == expected


def test_each_setting_can_be_given():
    answers = Answers("ghostty 1.4.0", True, True, {}, None)
    settings = choose_settings(answers, transport="text", pixel_ratio=1.5, in_flight=2)
    assert settings.transport.name == "text"
    assert (settings.pixel_ratio, settings.in_flight) == (1.5, 2)
    # As text by choice is as text by need.
    assert choose_settings(answers, transport="text").in_flight == 3


@pytest.mark.parametrize(
    "wrong", [{"transport": "pigeon"}, {"pixel_ratio": 0}, {"in_flight": 4}]
)
def test_a_wrong_setting_is_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        choose_settings(Answers("ghostty", True, True, {}, None), **wrong)


class PtyTerminal:
    """The other end of a real terminal device, which answers in a thread."""

    def __init__(self, *, pictures=True, reads_memory=True, silent=False) -> None:
        self.master, self._slave = pty.openpty()
        self.device = os.ttyname(self._slave)
        self.pictures, self.reads_memory, self.silent = pictures, reads_memory, silent
        self.set_size(24, 80, 800, 480)
        self.asked = ""
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def set_size(self, rows, columns, width, height) -> None:
        packed = struct.pack("HHHH", rows, columns, width, height)
        fcntl.ioctl(self._slave, termios.TIOCSWINSZ, packed)

    def _serve(self) -> None:
        while not self.asked.endswith("\x1b[c"):
            try:
                self.asked += os.read(self.master, 65536).decode()
            except OSError:
                return
        if self.silent:
            return
        if self.reads_memory:
            name = re.search(r"t=s;([^\x1b]*)", self.asked)[1]
            import base64

            _shared_memory.remove(base64.b64decode(name).decode().lstrip("/"))
        can = "\x1b_Gi=1000000;OK\x1b\\" if self.pictures else ""
        os.write(self.master, (can + REPLY).encode())

    def close(self) -> None:
        os.close(self._slave)
        os.close(self.master)
        self._thread.join(timeout=2)


@pytest.fixture
def terminal_of():
    made = []

    def make(**options) -> PtyTerminal:
        made.append(PtyTerminal(**options))
        return made[-1]

    yield make
    for terminal in made:
        terminal.close()


def _settings_of(terminal) -> list:
    settings = termios.tcgetattr(terminal._slave)
    settings[3] &= ~termios.PENDIN  # macOS sets this one by itself
    return settings


def test_a_terminal_on_this_machine(terminal_of):
    terminal = terminal_of()
    before = _settings_of(terminal)
    link = TerminalLink(terminal.device)
    assert link.answers.name == "ghostty 1.4.0"
    assert link.settings.transport.name == "shared memory"
    assert link.size() == (24, 80, 10, 20)
    assert _settings_of(terminal) == before
    link.close()


def test_a_terminal_that_cannot_read_memory_gets_text(terminal_of):
    link = TerminalLink(terminal_of(reads_memory=False).device)
    assert link.settings.transport.name == "text"
    link.close()


def test_without_a_size_in_pixels_the_cell_it_told_counts(terminal_of):
    terminal = terminal_of()
    terminal.set_size(24, 80, 0, 0)
    link = TerminalLink(terminal.device)
    assert link.size() == (24, 80, 16, 34)
    link.close()


@pytest.mark.parametrize(
    ("window", "cell"),
    [
        # Ghostty counts an edge too narrow for a row: this looks like 35.
        ((32, 157, 157 * 16, 32 * 34 + 32), (16, 34)),
        ((32, 157, 157 * 16, 32 * 34), (16, 34)),
        # A font of another size, which it has not told yet.
        ((28, 125, 125 * 20, 28 * 40 + 10), (20, 40)),
        ((60, 200, 200 * 8, 60 * 17), (8, 17)),
    ],
)
def test_the_cell_it_told_counts_while_it_can_be(terminal_of, window, cell):
    terminal = terminal_of()
    link = TerminalLink(terminal.device)
    terminal.set_size(*window)
    assert link.size() == (*window[:2], *cell)
    link.close()


def test_a_terminal_without_pictures_is_refused(terminal_of):
    with pytest.raises(RuntimeError, match=r"ghostty 1\.4\.0.*shows no pictures"):
        TerminalLink(terminal_of(pictures=False).device)


def test_vs_code_is_told_which_setting_to_turn_on(terminal_of, monkeypatch):
    monkeypatch.setattr(
        "tests.gui.terminal.test_link.REPLY", "\x1bP>|xterm.js(5.6)\x1b\\\x1b[?1c"
    )
    with pytest.raises(RuntimeError, match=r"terminal\.integrated\.enableImages"):
        TerminalLink(terminal_of(pictures=False).device)


def test_a_silent_terminal_is_given_up(terminal_of, monkeypatch):
    monkeypatch.setattr(_link, "ASK_TIMEOUT_S", 0.2)
    with pytest.raises(RuntimeError, match="unknown"):
        TerminalLink(terminal_of(silent=True).device)


def test_something_else_is_no_terminal(tmp_path):
    path = tmp_path / "file"
    path.touch()
    with pytest.raises(RuntimeError, match="not a terminal of yours"):
        TerminalLink(str(path))


def test_a_terminal_that_is_gone_raises_nothing(terminal_of):
    terminal = terminal_of()
    link = TerminalLink(terminal.device)
    os.close(terminal.master)
    link.write("hello")
    link.write("hello")
    assert link.lost
    link.close()
    terminal.master = os.open(os.devnull, os.O_RDONLY)  # for the fixture to close


# -- the input -------------------------------------------------------------------


def test_answers_are_taken_out_of_the_input_wherever_it_is_cut():
    text = "ab\x1b_Gi=7;OK\x1b\\c\x1b[A\x1b_Gi=12,p=1;ENOENT: gone\x1b\\d"
    for cut in range(len(text) + 1):
        got = []
        answers = AnswerFilter(lambda *answer, got=got: got.append(answer), print)
        rest = answers.feed(text[:cut]) + answers.feed(text[cut:])
        assert rest + answers.release() == "abc\x1b[Ad"
        assert got == [(7, "OK"), (12, "ENOENT: gone")]


def test_the_size_of_a_cell_is_taken_out_wherever_it_is_cut():
    text = "ab\x1b[6;34;16tc\x1b[6~\x1b[6;5~d"  # two keys among it
    for cut in range(len(text) + 1):
        got = []
        answers = AnswerFilter(print, lambda *cell, got=got: got.append(cell))
        rest = answers.feed(text[:cut]) + answers.feed(text[cut:])
        assert rest + answers.release() == "abc\x1b[6~\x1b[6;5~d"
        assert got == [(16, 34)]


def test_a_lone_escape_is_kept_until_it_is_released():
    answers = AnswerFilter(print, print)
    assert answers.feed("\x1b") == ""
    assert answers.release() == "\x1b"
    assert answers.feed("[A") == "[A"


# -- encoding --------------------------------------------------------------------


@pytest.mark.parametrize("holes", [False, True])
def test_an_exact_picture_keeps_every_color(holes):
    from PIL import Image

    frame = np.random.default_rng(0).integers(0, 256, (20, 30, 4), np.uint8)
    frame[..., 3] = 255
    frame[:5, :5, 3] = 0 if holes else 255
    png = encode_png(frame, exact=True, holes=holes)
    import io

    back = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    assert np.array_equal(back[..., 3], frame[..., 3])
    assert np.array_equal(back[5:, 5:], frame[5:, 5:])


def test_a_long_picture_is_sent_in_parts():
    parts = png_parts(bytes(range(256)) * 40, quiet=True)
    commands = parts.commands("a=T,i=3")
    assert commands[0].startswith("\x1b_Ga=T,i=3,f=100,t=d,m=1;")
    assert all("m=1,q=2;" in command for command in commands[1:-1])
    assert commands[-1].startswith("\x1b_Gm=0,q=2;")


# -- shared memory ---------------------------------------------------------------


def test_memory_of_a_killed_process_is_removed():
    import subprocess
    import sys

    code = (
        "import os, signal, numpy as np\n"
        "from cellier.gui.terminal._shared_memory import put_frame\n"
        "print(put_frame(np.zeros((4, 4, 4), np.uint8)), flush=True)\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    name = done.stdout.strip()
    assert name.startswith("cel"), done.stderr
    marker = _shared_memory._folder() / name.partition("_")[0]
    for _ in range(100):  # another test process may be at it already
        _shared_memory.remove_left_over()
        if not marker.exists():
            break
        time.sleep(0.02)
    assert not _shared_memory.remove(name)


def test_a_full_set_of_blocks_says_so():
    names = [_shared_memory.create(4, lambda _: None) for _ in range(64)]
    try:
        with pytest.raises(RuntimeError, match="not read any of 64"):
            _shared_memory.create(4, lambda _: None)
    finally:
        removed = [_shared_memory.remove(name) for name in names]
    assert all(removed)
