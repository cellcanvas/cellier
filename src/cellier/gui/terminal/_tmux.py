"""Pictures through tmux: in envelopes, onto placeholder cells, with answers back.

tmux hands a sequence to the terminal around it only in an envelope, and does
not know that it drew a picture.  So the picture is tied to cells of a special
character, which tmux moves and hides like any text.

The terminal's answers reach tmux as input, and it would type them into the
active pane.  A picture therefore asks for no answer, and a one-pixel question
follows it.  Its answer is always the same bytes: `TmuxPane.route` makes tmux
take them for a key of its own, bound to "send this to the viewer's pane".

Those keys are set in the tmux server and outlive a killed viewer.  Each viewer
notes them in tmux with its process id, and the next one removes what dead ones
left.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import NamedTuple

#: tmux drops a sequence of more than 1 MiB.
LIMIT = 900_000
#: tmux has 1000 keys for users.  The low ones may be taken by the user.
_SLOTS = range(100, 1000)
_NOTE = "@cellier-"

PLACEHOLDER = "\U0010eeee"
#: Kitty's marks for rows and columns, the first 200, as ranges of code points.
ROW_MARKS = [
    chr(code)
    for first, _, last in (
        part.partition("-")
        for part in (
            "305 30D-30E 310 312 33D-33F 346 34A-34C 350-352 357 35B 363-36F 483-487 "
            "592-595 597-599 59C-5A1 5A8-5A9 5AB-5AC 5AF 5C4 610-617 657-65B 65D-65E "
            "6D6-6DC 6DF-6E2 6E4 6E7-6E8 6EB-6EC 730 732-733 735-736 73A 73D 73F-741 "
            "743 745 747 749-74A 7EB-7F1 7F3 816-819 81B-823 825-827 829-82D 951 "
            "953-954 F82-F83 F86-F87 135D-135F 17DD 193A 1A17 1A75-1A7C 1B6B 1B6D-1B73 "
            "1CD0-1CD2 1CDA-1CDB 1CE0 1DC0-1DC1 1DC3-1DC9 1DCB-1DCC 1DD1-1DE6 1DFE "
            "20D0-20D1"
        ).split()
    )
    for code in range(int(first, 16), int(last or first, 16) + 1)
]


class Client(NamedTuple):
    """A terminal that shows a tmux session.

    Parameters
    ----------
    pid : str
        Process id of its ``tmux attach``.
    name : str
        Its ``TERM``.
    features : frozenset of str
        What tmux uses of it, such as ``"RGB"``.
    kind : str
        What it answered when tmux asked for its name.
    """

    pid: str
    name: str
    features: frozenset[str]
    kind: str


class TmuxPane:
    """A tmux pane that a viewer draws in.

    Parameters
    ----------
    socket : str
        Path of the tmux server's socket.
    pane : str
        The pane's id, such as ``"%3"``.
    """

    def __init__(self, socket: str, pane: str) -> None:
        self.socket, self.pane = socket, pane
        #: Key slot -> the number whose answer it stands for.
        self._keys: dict[int, int] = {}
        self._note = f"{_NOTE}{os.getpid()}-{pane.lstrip('%')}"
        self._passthrough = ""

    @classmethod
    def around(cls, device: str) -> TmuxPane | None:
        """The pane whose terminal is *device*, or None when it is in no tmux.

        ``TMUX`` alone does not say so: a terminal started from a tmux pane has
        it too.
        """
        value = os.environ.get("TMUX", "")
        if not value:
            return None
        server = cls(value.rsplit(",", 2)[0], "")
        try:
            panes = server.run("list-panes", "-a", "-F", "#{pane_tty} #{pane_id}")
        except (RuntimeError, FileNotFoundError):  # no such server, or no tmux
            return None
        for line in panes.splitlines():
            tty, _, pane = line.partition(" ")
            if tty == device:
                return cls(server.socket, pane)
        return None

    def run(self, *args: str, check: bool = True) -> str:
        """Run a tmux command and return its output."""
        done = subprocess.run(
            ["tmux", "-S", self.socket, *args], text=True, capture_output=True
        )
        if check and done.returncode:
            raise RuntimeError(f"tmux {args[0]}: {done.stderr.strip()}")
        return done.stdout.strip("\n")

    # -- numbers -----------------------------------------------------------------

    def number(self, canvas: int, at: int) -> int:
        """Picture number *at* (0 to 3) of a canvas (0 to 15) in this pane.

        All panes share the terminal's picture numbers.  This one is also the
        color of the cells that show the picture, so it has 24 bits.
        """
        pane = int(self.pane.lstrip("%")) % 0x4000
        return 0x500000 + (pane << 6 | canvas << 2 | at)

    def answer_number(self, canvas: int, at: int) -> int:
        """The number of a question of a canvas; *at* 3 is "are you there?"."""
        return 0x10000000 + self.number(canvas, at)

    # -- answers -----------------------------------------------------------------

    def open(self) -> None:
        """Let pictures through, and clean up after viewers that were killed."""
        remove_left_over(self)
        option = ("-t", self.pane, "allow-passthrough")
        self._passthrough = self.run("show-options", "-pqv", *option)
        self.run("set-option", "-p", *option, "on")

    def route(self, numbers: list[int]) -> None:
        """Send the terminal's answers to *numbers* to this pane."""
        taken = re.findall(r"^user-keys\[(\d+)\]", self._user_keys(), re.M)
        busy = {int(slot) for slot in taken} | set(self._keys)
        free = (slot for slot in _SLOTS if slot not in busy)
        new = {}
        for number in numbers:
            slot = next(free, None)
            if slot is None:
                raise RuntimeError("tmux has no free user-keys for the viewer.")
            new[slot] = number
        # The note first: a key that no note names would stay for ever.
        self._keys |= new
        self._write_note()
        for slot, number in new.items():
            answer = f"\x1b_Gi={number};OK\x1b\\"
            send = ["send-keys", "-t", self.pane, "-H"]
            send += [f"{byte:02x}" for byte in answer.encode()]
            # Also in the prefix table, and staying there.  Otherwise an answer
            # that comes between the prefix and the next key cancels the prefix.
            stay = ["\\;", "switch-client", "-T", "prefix"]
            self.run(
                *("set-option", "-s", f"user-keys[{slot}]", answer, ";"),
                *("bind-key", "-n", f"User{slot}", *send, ";"),
                *("bind-key", "-T", "prefix", f"User{slot}", *send, *stay),
            )

    def unroute(self, numbers: list[int]) -> None:
        """Forget the keys for *numbers*."""
        gone = [slot for slot, number in self._keys.items() if number in numbers]
        _remove_keys(self, gone)
        for slot in gone:
            del self._keys[slot]
        self._write_note()

    def close(self) -> None:
        """Put tmux back as it was."""
        _remove_keys(self, self._keys)
        self._keys = {}
        option = ("-t", self.pane, "allow-passthrough")
        if self._passthrough:
            self.run("set-option", "-p", *option, self._passthrough, check=False)
        else:
            self.run("set-option", "-pu", *option, check=False)
        self.run("set-option", "-su", self._note, check=False)

    def _user_keys(self) -> str:
        return self.run("show-options", "-s", "user-keys", check=False)

    def _write_note(self) -> None:
        slots = ",".join(map(str, self._keys))
        self.run("set-option", "-s", self._note, f"{self.pane} {slots}", check=False)

    # -- the terminals around it -------------------------------------------------

    def clients(self) -> list[Client]:
        """The terminals that show this pane's session now."""
        form = "\t".join(
            f"#{{client_{name}}}"
            for name in ("pid", "termname", "termfeatures", "termtype")
        )
        lines = self.run("list-clients", "-t", self.pane, "-F", form).splitlines()
        found = []
        for line in lines:
            pid, name, features, kind = (*line.split("\t"), "", "", "")[:4]
            found.append(Client(pid, name, frozenset(features.split(",")), kind))
        return found

    def has_mouse(self) -> bool:
        """Whether tmux passes the mouse on."""
        return self.run("display-message", "-p", "-t", self.pane, "#{mouse}") != "0"

    # -- writing -----------------------------------------------------------------

    def wrap(self, commands: list[str]) -> str:
        """Put *commands* in envelopes for the terminal around tmux.

        All parts of a picture go in one if they fit.  Another viewer's parts
        then cannot come between them, which Kitty's protocol forbids.
        """
        envelopes: list[list[str]] = [[]]
        size = 0
        for command in commands:
            command = command.replace("\x1b", "\x1b\x1b")
            if envelopes[-1] and size + len(command) > LIMIT:
                envelopes.append([])
                size = 0
            envelopes[-1].append(command)
            size += len(command)
        return "".join(f"\x1bPtmux;{''.join(e)}\x1b\\" for e in envelopes if e)


def placeholder_cells(row: int, width: int) -> str:
    """One row of a picture's cells.

    The first names the row and the column, and each other one continues the
    cell on its left.  The color of the text names the picture.
    """
    if row >= len(ROW_MARKS):  # no marks left: such a terminal shows blanks there
        return " " * width
    first = PLACEHOLDER + ROW_MARKS[row] + ROW_MARKS[0]
    return first + PLACEHOLDER * (width - 1)


def _remove_keys(tmux: TmuxPane, slots) -> None:
    for slot in slots:
        for args in (
            ("set-option", "-su", f"user-keys[{slot}]"),
            ("unbind-key", "-n", f"User{slot}"),
            ("unbind-key", "-T", "prefix", f"User{slot}"),
        ):
            tmux.run(*args, check=False)


def remove_left_over(tmux: TmuxPane) -> int:
    """Remove what killed viewers left in this tmux server; return how many."""
    notes = re.findall(
        rf'^{_NOTE}(\d+)-(\d+) "?(%\d+) ?([\d,]*)"?$',
        tmux.run("show-options", "-s", check=False),
        re.M,
    )
    count = 0
    for pid, number, pane, slots in notes:
        if _alive(int(pid)):
            continue
        _remove_keys(tmux, [int(slot) for slot in slots.split(",") if slot])
        tmux.run("set-option", "-pu", "-t", pane, "allow-passthrough", check=False)
        tmux.run("set-option", "-su", f"{_NOTE}{pid}-{number}", check=False)
        count += 1
    return count


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
