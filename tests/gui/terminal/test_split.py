"""Opening a pane from a program, without one: what would be run."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from cellier.convenience import Layout, Viewer, show_terminal
from cellier.gui.terminal import CannotSplit, _pane, _split, open_split
from cellier.scene.dims import spatial_axes
from tests.gui.terminal._program import OuterTerminal, wait


@pytest.fixture
def no_tmux(monkeypatch):
    for name in ("TMUX", "TMUX_PANE", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(os, "ttyname", lambda _file: "/dev/ttys9")
    return monkeypatch


def test_it_says_where_it_cannot(no_tmux):
    with pytest.raises(ValueError, match="direction"):
        open_split(["true"], "sideways")
    no_tmux.setenv("TERM_PROGRAM", "vscode")
    with pytest.raises(CannotSplit, match="Only Ghostty"):
        open_split(["true"])
    no_tmux.setattr(sys, "platform", "darwin")
    no_tmux.setenv("TERM_PROGRAM", "ghostty")
    no_tmux.setenv("SSH_CONNECTION", "x")
    with pytest.raises(CannotSplit, match="Only Ghostty"):
        open_split(["true"])


def test_the_script_for_ghostty(no_tmux):
    ran = []

    def run(argv, **options):
        ran.append((argv, options["input"]))
        return subprocess.CompletedProcess(argv, ran[1:] != [], "", "not allowed")

    no_tmux.setattr(sys, "platform", "darwin")
    no_tmux.setenv("TERM_PROGRAM", "ghostty")
    no_tmux.setattr(_split.subprocess, "run", run)
    open_split(["echo", 'a "b" c'], "down", env={"NAME": "a value"})
    argv, script = ran[0]
    assert argv == ["osascript", "-"]
    assert 'whose tty is "/dev/ttys9"' in script
    assert "split origin direction down" in script
    assert '{"NAME=a value"}' in script
    with pytest.raises(CannotSplit, match="not allowed"):
        open_split(["true"])


def test_the_pane_closes_unless_the_command_failed(tmp_path):
    """In a terminal, with an ``osascript`` that writes down its script."""
    fake = tmp_path / "osascript"
    fake.write_text(f"#!/bin/sh\nprintf '%s' \"$2\" > {tmp_path}/script\n")
    fake.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}"}

    def run(*argv: str) -> int:
        command = [sys.executable, "-c", _split._RUN_AND_CLOSE, *argv]
        terminal = OuterTerminal(command, env=env)
        code = terminal.process.wait(10)
        terminal.close()
        return code

    script = tmp_path / "script"
    assert run("false") == 1
    time.sleep(0.3)
    assert not script.exists()
    assert run("sh", "-c", f'echo "$1" > {tmp_path}/out', "sh", "a 'b'") == 0
    assert (tmp_path / "out").read_text() == "a 'b'\n"
    assert wait(lambda: script.exists() and script.read_text().endswith('")'))
    assert 'to close (first terminal whose tty is "/dev/' in script.read_text()


def test_what_the_user_is_told(monkeypatch, tmp_path):
    monkeypatch.setenv("TERM_PROGRAM", "vscode")
    monkeypatch.delenv("CELLIER_PANES", raising=False)
    told = _pane.how_to_lend()
    assert told.startswith("Split this terminal")
    assert "\n    cellier-pane\n" in told
    monkeypatch.setenv("TERM_PROGRAM", "x")
    monkeypatch.setenv("SSH_CONNECTION", "x")
    monkeypatch.setenv("CELLIER_PANES", str(tmp_path))
    told = _pane.how_to_lend()
    assert told.startswith("Connect to this machine")
    assert f"CELLIER_PANES={tmp_path} cellier-pane" in told


def test_an_offer_of_a_dead_process_is_removed(monkeypatch, tmp_path):
    monkeypatch.setenv("CELLIER_PANES", str(tmp_path))
    gone = subprocess.Popen(["true"])
    gone.wait()
    offer = tmp_path / f"{gone.pid}.json"
    offer.write_text("{}")
    assert _pane._take_free() is None
    assert not offer.exists()
    mine = tmp_path / f"{os.getpid()}.json"
    mine.write_text('{"device": "/dev/ttys9", "tmux": ["/s", "%3"]}')
    pane = _pane._take_free()
    assert (pane.device, pane.tmux.pane) == ("/dev/ttys9", "%3")
    assert _pane._take_free() is None, "taken twice"
    pane.release()
    assert _pane._take_free() is not None


def test_it_needs_a_loop():
    axes = spatial_axes("z", "y", "x")
    viewer = Viewer(axes, displayed_axes=("y", "x"), gui="terminal")
    with pytest.raises(RuntimeError, match="run_terminal"):
        show_terminal(viewer, Layout.single(object()))
    other = Viewer(axes, displayed_axes=("y", "x"), gui="offscreen")
    with pytest.raises(ValueError, match="offscreen"):
        show_terminal(other, Layout.single(object()))
