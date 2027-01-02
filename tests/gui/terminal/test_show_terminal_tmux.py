"""`show_terminal` in a real tmux: it opens and closes a split beside IPython."""

from __future__ import annotations

import os
import re
import shutil
import signal
import time

import pytest

from tests.gui.terminal._program import wait
from tests.gui.terminal._tmux import Tmux
from tests.gui.terminal.test_show_terminal import Prompt, ipython

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="needs tmux")


class InTmux:
    """IPython in a tmux pane."""

    def __init__(self, folder, **options) -> None:
        argv, env = ipython(folder)
        del env["SSH_CONNECTION"]
        variables = [f"{name}={value}" for name, value in env.items()]
        self.tmux = Tmux(["env", *variables, *argv], **options)
        self.folder = folder / "panes"

    def start(self, **options) -> Prompt:
        self.tmux.attach(**options)
        self.tmux.start()
        self.prompt = Prompt(self.tmux.outer, self.tmux.screen)
        assert self.prompt.value("40 + 2") == "42"
        return self.prompt

    def panes(self) -> list[str]:
        return self.tmux("list-panes", "-t", "check:0", "-F", "#{pane_id}").split()

    def show(self, more: str = "") -> None:
        count = len(self.tmux.outer.pictures)
        self.prompt.run(f"handle = show_terminal(viewer, layout{more})")
        came = wait(lambda: len(self.tmux.outer.pictures) > count)
        assert came, self.tmux.screen()[-3000:]
        self.tmux.outer.settle()


@pytest.fixture
def in_tmux(tmp_path):
    made = []

    def make(**options) -> InTmux:
        made.append(InTmux(tmp_path, **options))
        return made[-1]

    yield make
    for each in made:
        each.tmux.close()


@pytest.mark.parametrize("reads_memory", [True, False])
def test_a_split_opens_and_closes(in_tmux, reads_memory):
    both = in_tmux()
    prompt = both.start(reads_memory=reads_memory)
    outer, tmux = both.tmux.outer, both.tmux
    both.show()
    assert len(both.panes()) == 2
    place = "#{pane_id} #{pane_left} #{pane_active}"
    panes = [p.split() for p in tmux("list-panes", "-F", place).splitlines()]
    (viewer, left, active) = next(p for p in panes if p[0] != tmux.pane)
    assert int(left) > 30
    assert active == "0", "the prompt lost the keyboard"

    first, count = outer.pictures[-1][2], len(outer.pictures)
    prompt.run("image.single.color_map = 'magma'")
    assert wait(lambda: len(outer.pictures) > count)
    assert outer.settle() != first

    # Typing while pictures and their answers are on their way.
    column = int(left) + 10
    for at, letter in enumerate("typed = 'abcdefghijklmnopqrstuvwxyz'"):
        outer.mouse(64 + at % 2, column, 10)
        outer.type(letter)
        time.sleep(0.01)
    outer.type("\r")
    assert prompt.value("typed") == "abcdefghijklmnopqrstuvwxyz"
    assert ";OK" not in tmux.screen()
    assert not outer.broken

    tmux("send-keys", "-t", viewer, "q")
    assert wait(lambda: len(both.panes()) == 1, 5)
    assert prompt.value("handle.is_open") == "False"
    assert tmux.traces() == []
    both.show(", split='down'")
    tops = tmux("list-panes", "-F", "#{pane_top}").split()
    assert sorted(map(int, tops))[1] > 10
    prompt.run("handle.close()")
    assert wait(lambda: len(both.panes()) == 1, 5)
    assert not list(both.folder.iterdir())


def test_two_viewers(in_tmux):
    both = in_tmux()
    prompt, outer = both.start(), both.tmux.outer
    both.show()
    prompt.run("second, other, its_layout = make(1)")
    prompt.run("handle2 = show_terminal(second, its_layout, split='down')")
    assert wait(lambda: len(both.panes()) == 3)
    outer.settle()
    count = len(outer.pictures)
    prompt.run("image.single.color_map = other.single.color_map = 'magma'")

    def viewers() -> set[int]:
        return {int(keys["i"]) >> 6 for _, keys, _ in outer.pictures[count:]}

    assert wait(lambda: len(viewers()) == 2), "not both show the edit"
    prompt.run("handle2.close()")
    assert wait(lambda: len(both.panes()) == 2, 5)
    assert prompt.value("handle.is_open") == "True"


def test_a_killed_prompt_closes_the_split_and_cleans_tmux(in_tmux):
    both = in_tmux()
    prompt = both.start()
    both.show()
    pid = int(re.search(r"\d+", prompt.value("__import__('os').getpid()"))[0])
    assert both.tmux.traces()
    os.kill(pid, signal.SIGKILL)
    assert wait(lambda: len(both.panes()) == 1, 8)
    assert both.tmux.traces() == []


def test_a_refused_terminal_closes_its_split(in_tmux):
    both = in_tmux(true_color=False)
    prompt = both.start(name="xterm.js(5.6.0)", reads_memory=False)
    said = prompt.run("handle = show_terminal(viewer, layout)")
    assert "noplaceholdercells" in "".join(said.split())
    assert wait(lambda: len(both.panes()) == 1, 5)
    assert both.tmux.traces() == []
