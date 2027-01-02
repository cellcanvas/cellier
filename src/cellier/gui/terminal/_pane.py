"""Find a pane that is lent to viewers, or get one.

The pane's side is the ``cellier-pane`` command (``cellier_pane``).  It offers
its terminal in a file, and a viewer takes it with a second file, which only one
can make.  While that file is there the pane is the viewer's.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import TYPE_CHECKING

import cellier_pane
from cellier.gui.terminal._split import CannotSplit, open_split
from cellier.gui.terminal._tmux import TmuxPane

if TYPE_CHECKING:
    from pathlib import Path

    from cellier.gui.terminal._split import Direction

#: How long a pane that was opened here may take to offer itself.
OPEN_TIMEOUT_S = 20.0


class LentPane:
    """A terminal pane that a viewer has to itself until `release`.

    Parameters
    ----------
    device : str
        Path of its terminal device.
    tmux : TmuxPane or None
        The tmux pane that it is, if it is one.
    claim : Path
        The file that says so.
    """

    def __init__(self, device: str, tmux: TmuxPane | None, claim: Path) -> None:
        self.device, self.tmux, self._claim = device, tmux, claim

    def release(self) -> None:
        """Give it back.  Safe to call more than once."""
        self._claim.unlink(missing_ok=True)


def claim_pane(split: Direction = "right") -> LentPane:
    """Take a pane that waits, or open one, or ask the user for one and wait.

    Parameters
    ----------
    split : "right", "left", "up" or "down"
        Where a new pane goes.
    """
    pane = _take_free()
    if pane is not None:
        return pane
    argv = [sys.executable, cellier_pane.__file__, "--once"]
    env = {
        cellier_pane.FOLDER_VARIABLE: str(cellier_pane.folder()),
        "PATH": os.environ.get("PATH", os.defpath),  # for tmux
    }
    deadline = time.monotonic() + OPEN_TIMEOUT_S
    try:
        open_split(argv, split, env=env)
    except CannotSplit:
        # The user opens one, and takes as long as that takes.
        deadline = float("inf")
        print(how_to_lend(), flush=True)
    while (pane := _take_free()) is None:
        if time.monotonic() > deadline:
            raise RuntimeError(
                "A pane was opened beside this one, but it offers no terminal. "
                "See there what went wrong."
            )
        time.sleep(cellier_pane.POLL_S)
    return pane


def how_to_lend() -> str:
    """What the user has to do where no pane can be opened from here."""
    first = "Open another terminal on this machine and run there:"
    if "SSH_CONNECTION" in os.environ:
        first = "Connect to this machine in another terminal and run there:"
    if os.environ.get("TERM_PROGRAM") == "vscode":  # only a hint: a guess will do
        first = "Split this terminal (Cmd+\\ or Ctrl+Shift+5) and run there:"
    command = "cellier-pane"
    if os.environ.get(cellier_pane.FOLDER_VARIABLE):
        command = f"{cellier_pane.FOLDER_VARIABLE}={cellier_pane.folder()} {command}"
    here = os.path.join(os.path.dirname(sys.executable), "cellier-pane")
    also = f"or, if it is not found, {here}"
    return f"{first}\n\n    {command}\n\n({also})\nWaiting for it; Ctrl+C gives up."


def _take_free() -> LentPane | None:
    """Claim the newest pane that waits, if one does."""
    found = []
    for path in cellier_pane.folder().glob("*.json"):
        if not cellier_pane.is_alive(int(path.stem)):
            path.unlink(missing_ok=True)
            path.with_suffix(".viewer").unlink(missing_ok=True)
        elif not path.with_suffix(".viewer").exists():
            found.append(path)
    for path in sorted(found, key=_age):
        claim = path.with_suffix(".viewer")
        try:
            with open(claim, "x") as file:
                file.write(str(os.getpid()))
        except FileExistsError:  # another prompt was faster
            continue
        try:
            offer = json.loads(path.read_text())
        except FileNotFoundError:  # it has just ended
            claim.unlink(missing_ok=True)
            continue
        tmux = TmuxPane(*offer["tmux"]) if offer["tmux"] else None
        return LentPane(offer["device"], tmux, claim)
    return None


def _age(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return float("inf")
