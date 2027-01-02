"""`show_terminal` at a real IPython prompt, with the test as both terminals."""

from __future__ import annotations

import os
import re
import signal
import termios
import time
from pathlib import Path

import pytest

import cellier_pane
from tests.gui.terminal._program import OuterTerminal, python, wait

pytest.importorskip("IPython")

SCRIPT = Path(__file__).with_name("_prompt_script.py")
VSCODE = {"name": "xterm.js(5.6.0)", "reads_memory": False}
WAITS = "waits for a viewer"


def ipython(folder: Path, *more: str) -> tuple[list[str], dict]:
    """The command that starts the prompt, and its environment."""
    options = ["--no-banner", "--no-confirm-exit", "--HistoryManager.enabled=False"]
    options += ["--TerminalInteractiveShell.term_title=False", *more]
    options += ["-i", str(SCRIPT)]
    root = Path(__file__).parents[3]
    env = {
        "IPYTHONDIR": str(folder / "ipython"),
        "CELLIER_PANES": str(folder / "panes"),
        "PYTHONPATH": str(root),
        # So that nobody's Ghostty is split.
        "SSH_CONNECTION": "test",
        # A wrong hint, as ssh passes it on.
        "LC_TERMINAL": "iTerm2",
    }
    return [*python(Path("-m")), "IPython", *options], env


class Prompt:
    """Types at the prompt and reads what it printed."""

    def __init__(self, terminal: OuterTerminal, screen=None) -> None:
        self.terminal, self.count = terminal, 0
        self._screen = screen or (lambda: terminal.text)

    def run(self, code: str, limit: float = 20.0) -> str:
        """Run a line; return what it printed."""
        self.count += 1
        before, after = f"<{self.count}", f"{self.count}>"
        # Made at run time, so that the echo of the line does not count.
        self.terminal.type(f"print('<' '{self.count}'); {code}\r")
        self.terminal.type(f"print('{self.count}' '>')\r")
        came = wait(lambda: after in self._screen(), limit)
        assert came, f"no answer to {code!r}:\n{self._screen()[-3000:]}"
        return self._screen().rsplit(after, 1)[0].rsplit(before, 1)[-1]

    def value(self, expression: str) -> str:
        out = self.run(f"print('[' '[', {expression}, ']' ']')")
        return re.findall(r"\[\[ (.*?) \]\]", out, re.S)[-1]


class Beside:
    """An IPython prompt in one terminal and a lent pane in another."""

    def __init__(self, folder: Path, **options) -> None:
        self.folder = folder / "panes"
        argv, env = ipython(folder)
        lend = python(Path(cellier_pane.__file__))
        self.pane = OuterTerminal(lend, env=env, **options)
        self.shell = OuterTerminal(argv, rows=40, env=env, **options)
        self.prompt = Prompt(self.shell)

    def show(self) -> bytes:
        assert wait(lambda: WAITS in self.pane.text)
        count, self.waited = len(self.pane.pictures), self.pane.text.count(WAITS)
        self.prompt.run("handle = show_terminal(viewer, layout)")
        assert wait(lambda: len(self.pane.pictures) > count), self.shell.text[-3000:]
        return self.pane.settle()

    def next_picture(self, action) -> bytes:
        count = len(self.pane.pictures)
        action()
        assert wait(lambda: len(self.pane.pictures) > count), "no new picture"
        return self.pane.settle()

    def waits_again(self) -> bool:
        """Whether the pane says so once more than when a viewer was shown."""
        return wait(lambda: self.pane.text.count(WAITS) > self.waited, 5)

    def echoes(self) -> bool:
        return bool(termios.tcgetattr(self.pane.slave)[3] & termios.ECHO)

    def close(self) -> None:
        for terminal in (self.shell, self.pane):
            if terminal.process.poll() is None:
                terminal.process.terminate()
            terminal.close()


@pytest.fixture
def beside(tmp_path):
    made = []

    def make(**options) -> Beside:
        made.append(Beside(tmp_path, **options))
        return made[-1]

    yield make
    for both in made:
        both.close()


@pytest.mark.parametrize("options", [{}, {"reads_memory": False}, VSCODE])
def test_edits_go_both_ways(beside, options):
    both = beside(**options)
    prompt, pane = both.prompt, both.pane
    first = both.show()
    assert prompt.value("handle") == "<TerminalViewerHandle open>"

    # From the prompt.
    edit = "image.single.color_map = 'magma'"
    magma = both.next_picture(lambda: prompt.run(edit))
    assert magma != first
    assert wait(lambda: "magma" in pane.text, 3)
    assert prompt.value("1 + 1") == "2"
    count = len(pane.pictures)
    time.sleep(0.7)
    assert len(pane.pictures) == count, "pictures are sent at rest"
    move = "viewer.controller.update_slice_indices(viewer.scene.id, {0: 5.0})"
    assert both.next_picture(lambda: prompt.run(move)) != magma

    # From the pane.
    camera = "viewer.get_camera_state().position"
    before = prompt.value(camera)
    points = [(20 + i, 10) for i in range(12)]
    both.next_picture(lambda: pane.drag(points))
    assert prompt.value(camera) != before
    both.next_picture(lambda: pane.type("d"))
    axes = "viewer.scene.dims.selection.displayed_axes"
    assert prompt.value(axes) == "(0, 1, 2)"
    # Nothing of the viewer is in the prompt's terminal, and nothing of the
    # prompt in the viewer's.
    assert not both.shell.pictures
    assert "handle" not in pane.text
    assert not pane.broken


def test_cells_that_take_long(beside):
    both = beside()
    prompt, pane = both.prompt, both.pane
    both.show()
    count = len(pane.pictures)
    prompt.run("scrub(handle, 6)")
    assert len(pane.pictures) - count >= 5

    def scroll_during(code: str) -> int:
        both.shell.type(f"{code}\r")
        time.sleep(0.4)
        count = len(pane.pictures)
        for _ in range(5):
            pane.mouse(64, 20, 10)
            time.sleep(0.05)
        time.sleep(0.4)
        return len(pane.pictures) - count

    assert scroll_during("import time; time.sleep(1.5)") == 0
    prompt.run("1")
    pane.settle()
    assert scroll_during("import asyncio; await asyncio.sleep(1.5)") > 0
    prompt.run("1")

    # Pressed while the cell runs: a moment earlier the prompt would take it.
    both.shell.type("print('cell' 'runs'); time.sleep(30)\r")
    assert wait(lambda: "cellruns" in both.shell.text)
    began = time.monotonic()
    both.shell.type("\x03")
    assert wait(lambda: "KeyboardInterrupt" in both.shell.text, 5)
    assert time.monotonic() - began < 5
    assert prompt.value("handle.is_open") == "True"


def test_closing_and_showing_again(beside):
    both = beside()
    prompt, pane = both.prompt, both.pane
    both.show()
    pane.type("q")
    assert both.waits_again()
    assert both.echoes()
    assert prompt.value("handle.is_open") == "False"
    prompt.run("image.single.color_map = 'gray'")
    both.show()
    columns = int(pane.pictures[-1][1]["c"])
    both.next_picture(lambda: pane.resize(36, 110))
    assert int(pane.pictures[-1][1]["c"]) == columns + 10

    # Back on the pane within one cell.
    count = len(pane.pictures)
    prompt.run("handle.close(); handle = show_terminal(viewer, layout)")
    assert wait(lambda: len(pane.pictures) > count)
    pane.settle()
    prompt.run("handle.close()")
    assert both.waits_again()

    # The prompt's own terminal.
    shell = both.shell
    shell.type("run_terminal(viewer, layout)\r")
    assert wait(lambda: shell.pictures)
    shell.settle()
    shell.type("q")
    time.sleep(0.5)
    assert prompt.value("40 + 2") == "42"

    both.show()
    shell.type("exit\r")
    assert shell.finish() == 0
    assert both.waits_again()
    last = shell.text[-600:]
    assert "Error" not in last, last
    assert "Task" not in last, last


def test_a_viewer_that_cannot_be_made_raises_at_the_prompt(beside):
    both = beside()
    both.waited = 1
    bad = "from cellier.convenience import Layout; "
    bad += "show_terminal(viewer, Layout.single(object(), appearance='right'))"
    both.shell.type(bad + "\r")
    expected = "Cannot render 'object' as a center node"
    assert wait(lambda: expected in both.shell.text, 15), both.shell.text[-3000:]
    assert both.waits_again()
    both.show()


def test_a_killed_prompt_gives_the_pane_back(beside):
    both = beside()
    both.show()
    assert not both.echoes()
    os.kill(both.shell.process.pid, signal.SIGKILL)
    both.shell.process.wait(5)  # until then it counts as alive
    assert both.waits_again()
    assert both.echoes()
    assert b"\x1b[?1003l" in both.pane.raw[-3000:]


def test_closing_the_pane_closes_the_viewer(beside):
    both = beside()
    both.show()
    both.pane.hang_up()
    assert wait(lambda: both.prompt.value("handle.is_open") == "False", 8)
    assert wait(lambda: not list(both.folder.iterdir()), 5)


def test_a_freed_viewer(beside):
    both = beside()
    both.show()
    both.pane.type("q")
    assert both.waits_again()
    prompt = both.prompt
    prompt.run("import weakref, gc; ref = weakref.ref(viewer)")
    prompt.run("viewer.controller.close()")
    prompt.run("del viewer, image, layout, handle")
    assert prompt.value("(gc.collect(), ref() is None)[1]") == "True"


def test_a_prompt_without_a_loop_is_refused(tmp_path):
    argv, env = ipython(tmp_path, "--simple-prompt")
    terminal = OuterTerminal(argv, rows=40, env=env)
    try:
        said = Prompt(terminal).run("handle = show_terminal(viewer, layout)")
        assert "simple prompt" in said
    finally:
        terminal.close()
