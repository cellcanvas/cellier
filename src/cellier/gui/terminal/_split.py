"""Run a command in a new pane beside this one, in tmux or in Ghostty."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, Literal

from cellier.gui.terminal._tmux import TmuxPane

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Direction = Literal["right", "left", "up", "down"]
"""Where a new pane goes."""

_TMUX_OPTIONS = {
    "right": ["-h"],
    "left": ["-h", "-b"],
    "down": ["-v"],
    "up": ["-v", "-b"],
}
#: How long Ghostty may take.  The first time, macOS asks the user.
_GHOSTTY_TIMEOUT_S = 60.0

# Ghostty keeps a pane open after a command that a script gave it.  So a helper
# closes it, once this process is gone: a pane with a running process asks first.
# The helper needs a session of its own, or it goes with the terminal's.
# A command that failed keeps its pane, with what it said.
_RUN_AND_CLOSE = """
import os, signal, subprocess, sys
signal.signal(signal.SIGINT, lambda *_: None)  # for the command, not for us
code = subprocess.call(sys.argv[1:])
if code == 0:
    close = (
        'while kill -0 "$1" 2>/dev/null; do sleep 0.05; done; osascript -e "$2"'
    )
    script = (
        'tell application "Ghostty" to close '
        f'(first terminal whose tty is "{os.ttyname(0)}")'
    )
    nothing = subprocess.DEVNULL
    subprocess.Popen(
        ["/bin/sh", "-c", close, "sh", str(os.getpid()), script],
        stdin=nothing, stdout=nothing, stderr=nothing, start_new_session=True,
    )
sys.exit(code)
"""


class CannotSplit(RuntimeError):
    """No pane can be opened beside this terminal from a program."""


def open_split(
    argv: Sequence[str],
    direction: Direction = "right",
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Run a command in a new pane beside this one.

    Works inside tmux, and in Ghostty on macOS when this runs on the same
    machine.  The keyboard stays in this pane.  The new one closes when the
    command ends; in Ghostty only if it ends without an error.

    Parameters
    ----------
    argv : Sequence[str]
        The command and its arguments.
    direction : "right", "left", "up" or "down"
        Where the pane goes.
    env : Mapping[str, str] or None
        Environment variables to set for it.  It does not get those of this
        process.

    Raises
    ------
    ValueError
        If *direction* is not one of the four.
    CannotSplit
        If this is another terminal, or it refused.
    """
    if direction not in _TMUX_OPTIONS:
        raise ValueError(
            f"direction must be one of {tuple(_TMUX_OPTIONS)}, got {direction!r}."
        )
    try:
        device = os.ttyname(0)
    except OSError:
        raise CannotSplit("This program does not run in a terminal.") from None
    tmux = TmuxPane.around(device)
    if tmux is not None:
        _split_tmux(tmux, argv, direction, env or {})
    elif _in_local_ghostty():
        _split_ghostty(device, argv, direction, env or {})
    else:
        raise CannotSplit("Only Ghostty on this Mac, and tmux, can be split from here.")


def _in_local_ghostty() -> bool:
    """A guess: the script that splits finds out, but it would start Ghostty."""
    return (
        sys.platform == "darwin"
        and os.environ.get("TERM_PROGRAM") == "ghostty"
        and "SSH_CONNECTION" not in os.environ
        and "SSH_TTY" not in os.environ
    )


def _split_tmux(
    tmux: TmuxPane, argv: Sequence[str], direction: str, env: Mapping[str, str]
) -> None:
    variables = [part for item in env.items() for part in ("-e", "=".join(item))]
    where = [*_TMUX_OPTIONS[direction], "-d", "-l", "50%", "-t", tmux.pane]
    try:
        tmux.run("split-window", *where, *variables, shlex.join(argv))
    except RuntimeError as error:
        raise CannotSplit(str(error)) from None


def _split_ghostty(
    device: str, argv: Sequence[str], direction: str, env: Mapping[str, str]
) -> None:
    def quote(text: str) -> str:
        return json.dumps(text, ensure_ascii=False)  # as AppleScript writes it

    # Ghostty starts it with a dash before its name, with which a virtual
    # environment's Python does not find its packages.  env takes the dash.
    command = shlex.join(["/usr/bin/env", sys.executable, "-c", _RUN_AND_CLOSE, *argv])
    variables = ", ".join(quote("=".join(item)) for item in env.items())
    script = f"""
tell application "Ghostty"
    set cfg to new surface configuration
    set command of cfg to {quote(command)}
    set initial working directory of cfg to {quote(os.getcwd())}
    set environment variables of cfg to {{{variables}}}
    set origin to first terminal whose tty is {quote(device)}
    split origin direction {direction} with configuration cfg
    focus origin
end tell
"""
    try:
        # On its stdin, so that *env* is not in the list of processes.
        done = subprocess.run(
            ["osascript", "-"],
            input=script,
            text=True,
            capture_output=True,
            timeout=_GHOSTTY_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise CannotSplit("Ghostty did not answer.") from None
    if done.returncode:
        raise CannotSplit(f"Ghostty did not open a pane: {done.stderr.strip()}")
