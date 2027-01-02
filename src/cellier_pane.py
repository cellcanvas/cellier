"""Lend this terminal pane to a viewer that runs at a prompt in another one.

Run ``cellier-pane`` in a second pane on the machine where IPython runs, and
then ``show_terminal(viewer, layout)`` at the prompt.

It waits, and never reads the terminal, so all keys go to the viewer.  It
outlives the viewer, and so puts the terminal right also after one that was
killed.

Outside the package and with the standard library only, because importing
cellier takes about a second and this has to be there at once.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import stat
import subprocess
import sys
import termios
import time
from contextlib import suppress
from pathlib import Path

#: Where panes are offered.  Fixed, because the prompt and the pane may have
#: other temporary folders.
FOLDER_VARIABLE = "CELLIER_PANES"
#: How often both sides look.
POLL_S = 0.1

_WAITING = (
    "This pane waits for a viewer: call show_terminal(viewer, layout) in IPython. "
    "Ctrl+C ends."
)
# What a viewer turns on.  Not inside tmux, which takes the first for a title.
# Then keys, focus reports, the mouse, its pixels, pasting, line wrap, the
# cursor, colors, and last the shell's screen.
_FORGET_PICTURES = "\x1b_Ga=d,d=A,q=2\x1b\\"
_RESET = (
    "\x1b[<u\x1b[?1004l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1015l\x1b[?1006l"
    "\x1b[?1016l\x1b[?2048l\x1b[?2026l\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[0m"
    "\x1b[?1049l"
)


def folder() -> Path:
    """The folder of this user's offers, made if it is not there.

    Raises
    ------
    RuntimeError
        If somebody else made it.
    """
    path = Path(os.environ.get(FOLDER_VARIABLE) or f"/tmp/cellier-lent-{os.getuid()}")
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError(f"{path} is not a folder of yours.")
    return path


def is_alive(pid: int) -> bool:
    """Whether a process is running."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _tmux_pane(device: str) -> list[str] | None:
    """Socket and id of the tmux pane that *device* is, if it is one."""
    value, pane = os.environ.get("TMUX", ""), os.environ.get("TMUX_PANE", "")
    if not value or not pane:
        return None
    socket = value.rsplit(",", 2)[0]
    command = ["tmux", "-S", socket, "display-message", "-p", "-t", pane]
    try:
        done = subprocess.run(
            [*command, "#{pane_tty}"], text=True, capture_output=True, check=False
        )
    except FileNotFoundError:
        return None
    # A terminal started from a tmux pane has the variables too.
    return [socket, pane] if done.stdout.strip() == device else None


def _wait_for_viewer(claim: Path) -> bool:
    """Wait until a viewer came and went; return whether it ended by itself."""
    while not claim.exists():
        time.sleep(POLL_S)
    while True:
        try:
            viewer = int(claim.read_text() or 0)
        except FileNotFoundError:
            return True
        if viewer and not is_alive(viewer):
            claim.unlink(missing_ok=True)
            return False
        time.sleep(POLL_S)


def lend(*, once: bool = False) -> None:
    """Offer this terminal to one viewer after the other, until Ctrl+C.

    Parameters
    ----------
    once : bool
        End after the first one.
    """
    device = os.ttyname(0)
    saved = termios.tcgetattr(0)
    offer = folder() / f"{os.getpid()}.json"
    claim, draft = offer.with_suffix(".viewer"), offer.with_suffix(".new")
    tmux = _tmux_pane(device)
    claim.unlink(missing_ok=True)  # of an earlier process with this number
    draft.write_text(json.dumps({"device": device, "tmux": tmux}))
    draft.rename(offer)
    for number in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(number, lambda *_: sys.exit(0))
    try:
        while True:
            print(_WAITING, flush=True)
            ended = _wait_for_viewer(claim)
            if once:
                offer.unlink(missing_ok=True)  # before another viewer takes it
            if not ended:
                # Nobody else put the terminal back.
                forget = _FORGET_PICTURES if tmux is None else ""
                os.write(1, (forget + _RESET).encode())
                if tmux is not None:
                    _take_back_keys(*tmux)
            with suppress(termios.error):
                termios.tcsetattr(0, termios.TCSAFLUSH, saved)
            if once:
                break
    except KeyboardInterrupt:
        print()
    finally:
        offer.unlink(missing_ok=True)
        claim.unlink(missing_ok=True)


def _take_back_keys(socket: str, pane: str) -> None:
    """Undo what a killed viewer set in the tmux server.

    In another process: this one does not import cellier.
    """
    code = (
        "import sys; from cellier.gui.terminal._tmux import TmuxPane, "
        "remove_left_over; remove_left_over(TmuxPane(*sys.argv[1:]))"
    )
    subprocess.run([sys.executable, "-c", code, socket, pane], check=False)


def main() -> None:
    """Run the ``cellier-pane`` command."""
    parser = argparse.ArgumentParser(
        prog="cellier-pane",
        description="Lend this terminal pane to a viewer at an IPython prompt.",
    )
    parser.add_argument(
        "--once", action="store_true", help="end when the first viewer is closed"
    )
    options = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("this needs a terminal")
    lend(once=options.once)


if __name__ == "__main__":
    main()
