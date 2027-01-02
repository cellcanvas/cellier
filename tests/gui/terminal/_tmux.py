"""A real tmux, started for a test and ended with it."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import tempfile
import time

from tests.gui.terminal._program import OuterTerminal, wait

ROWS, COLUMNS = 40, 120


class Tmux:
    """A tmux server with its own socket, and none of the user's settings."""

    def __init__(self, command: list[str], *, true_color: bool = True) -> None:
        self.folder = tempfile.mkdtemp(prefix="cellier-tmux-")
        self.base = ["tmux", "-S", f"{self.folder}/s", "-f", "/dev/null"]
        # Typed at a shell, so that the pane outlives the program.
        size = ["-x", str(COLUMNS), "-y", str(ROWS)]
        self("new-session", "-d", "-s", "check", *size, "env PS1='$ ' sh")
        self("set", "-g", "mouse", "on")
        if true_color:
            self("set", "-s", "terminal-features", "*:RGB")
        self.pane = self("list-panes", "-t", "check", "-F", "#{pane_id}")
        self.command = shlex.join(command)
        self.outer: OuterTerminal | None = None

    def __call__(self, *args: str) -> str:
        done = subprocess.run(
            [*self.base, *args], text=True, capture_output=True, timeout=10
        )
        if done.returncode:
            raise RuntimeError(f"tmux {args}: {done.stderr}")
        return done.stdout.strip()

    def attach(self, **options) -> OuterTerminal:
        """Show the session in a new terminal, in place of the earlier one."""
        if self.outer is not None:
            self("detach-client", "-s", "check")
            self.outer.close()
        argv = [*self.base, "attach", "-t", "check"]
        self.outer = OuterTerminal(argv, rows=ROWS, columns=COLUMNS, **options)
        assert wait(lambda: self("list-clients"), 5)
        time.sleep(0.4)
        return self.outer

    def start(self) -> None:
        """Run the program in the pane's shell."""
        self("send-keys", "-t", self.pane, "-l", self.command)
        self("send-keys", "-t", self.pane, "Enter")

    def press(self, *keys: str) -> None:
        self("send-keys", "-t", self.pane, *keys)

    def screen(self, pane: str | None = None) -> str:
        return self("capture-pane", "-p", "-J", "-S", "-", "-t", pane or self.pane)

    def traces(self) -> list[str]:
        """What a viewer set in this tmux server and did not take back."""
        keys = [k for k in self("list-keys").splitlines() if "User" in k]
        options = self("show-options", "-s").splitlines()
        ours = [o for o in options if "user-keys[" in o or "@cellier" in o]
        through = self("show-options", "-pqv", "-t", self.pane, "allow-passthrough")
        return [*keys, *ours, *([through] if through else [])]

    def close(self) -> None:
        subprocess.run([*self.base, "kill-server"], capture_output=True)
        if self.outer is not None:
            self.outer.close()
        shutil.rmtree(self.folder, ignore_errors=True)
