"""The terminal canvas: draws with the GPU and sends pictures to a terminal.

It knows no Textual.  A `Surface` says where the picture goes and writes; the
Textual widget that is one is in ``cellier.gui.terminal._canvas_widget``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np
from rendercanvas.base import BaseRenderCanvas

from cellier.gui.terminal import _shared_memory
from cellier.gui.terminal._kitty import UNDER_BACKGROUNDS, delete, question
from cellier.gui.terminal._loop import canvas_group
from cellier.render._canvas_listener import SILENT_LISTENER, CanvasListener

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Iterable

    from cellier.gui.terminal._kitty import Parts
    from cellier.gui.terminal._link import PictureNumbers, TerminalLink

#: A picture sent with few colors is followed by the exact one when nothing has
#: been drawn for this long.  A little longer than the stillness that ends a
#: camera motion, whose last frame then comes first.
EXACT_AFTER_S = 0.35
#: With no answer for this long, ask whether the terminal is there; then wait
#: twice as long each time, up to the second number.
ANSWER_TIMEOUT_S = 1.0
ASK_AGAIN_S = 5.0
#: Inside tmux no answer mostly means a hidden pane, and asking costs nothing
#: then; the picture should be there soon after the pane is.
ASK_AGAIN_IN_TMUX_S = 0.5
#: A refused picture is sent again after these, and then at the last interval.
REFUSED_S = (0.0, 0.1, 0.5, 2.0, 5.0, 15.0)
#: Above the text, no picture is sent before the window has kept its size for
#: this long.  VS Code's terminal stops for good when it is resized while it
#: decodes a picture (xterm.js 6.1: "improper continuation due to previous async
#: handler, giving up parsing"), and a window is resized in many steps.
RESIZE_QUIET_S = 0.5
#: Input is handed over this often while a draw has to wait.
INPUT_INTERVAL_S = 1 / 60

#: Before there is a terminal.
PLACEHOLDER_SIZE = (600, 600)


class Place(NamedTuple):
    """Where a canvas is in the terminal, in cells; the first cell is 1, 1."""

    row: int
    column: int
    columns: int
    rows: int


class Surface(Protocol):
    """What shows a canvas: some cells of a terminal.

    Parameters
    ----------
    link : TerminalLink
        The terminal.
    """

    link: TerminalLink

    def place(self) -> Place:
        """The cells that the picture fills.  May change without a resize."""
        ...

    def covered(self) -> Iterable[tuple[float, float, float, float]]:
        """What is in front, as fractions of the place: left, top, right, bottom.

        Asked only where pictures lie above the text.
        """
        ...

    def write(self, text: str) -> None:
        """Write *text* between other output, not inside it.  Returns at once."""
        ...

    def repaint(self) -> None:
        """Paint the placeholder cells again: they show another picture now."""
        ...


class _Sent:
    """A picture on its way: being encoded, or written and not answered."""

    def __init__(self) -> None:
        #: The number its answer carries; None until it is written.
        self.number: int | None = None
        self.started = time.perf_counter()
        self.written = 0.0
        self.block: str | None = None

    def release(self) -> None:
        """Remove the shared memory; the terminal has, unless it was lost."""
        if self.block is not None:
            _shared_memory.remove(self.block)
            self.block = None


class Traffic(NamedTuple):
    """How sending goes, for a status line.

    Parameters
    ----------
    encode_ms : float
        From the drawn frame to the written commands, last time.
    answer_ms : float
        From there to the terminal's answer, last time.
    size : int
        Characters written for the last picture.
    shown : int
        Pictures that the terminal took.
    refused : int
        Pictures that it did not take.
    waiting : bool
        It has not answered for a while, and nothing is sent.
    """

    encode_ms: float = 0.0
    answer_ms: float = 0.0
    size: int = 0
    shown: int = 0
    refused: int = 0
    waiting: bool = False


class TextualTerminalRenderCanvas(BaseRenderCanvas):
    """A canvas whose pictures are shown by a terminal.

    Only a few pictures are on their way at a time.  At that limit no draw
    starts, so the next picture sent is always the newest.  An answer that
    stays away does not end this: the canvas asks the terminal whether it is
    there, and sends the picture again once it says so.

    The canvas can exist without a terminal.  Then it has a placeholder size
    and draws nothing, but remembers that a draw was wanted.  So it can be made
    before its viewer is shown, and outlive the pane it was in.

    It draws on cellier's `viewer_loop`.
    """

    listener: CanvasListener = SILENT_LISTENER

    def __init__(self, **kwargs: Any) -> None:
        self._rc_canvas_group = canvas_group()
        self._is_closed = False
        self._surface: Surface | None = None
        self._numbers: PictureNumbers | None = None
        #: Something has asked for a draw that the limit held up.
        self._draw_waits = False
        #: Something has asked for a draw since the last one began.
        self._asked = False
        self._on_their_way: list[_Sent] = []
        #: The frame drawn last, and whether the terminal was sent it exactly.
        self._frame: np.ndarray | None = None
        self._is_sent = self._is_exact = False
        #: Send the same picture once more.
        self._again = False
        #: The viewer is about to close: nothing more is sent.
        self._is_leaving = False
        self._no_answer = False
        self._refused_in_a_row, self._refused_at = 0, 0.0
        #: Under the text: the number written last.
        self._last_number: int | None = None
        #: Above the text: the picture that is seen, and all that the terminal
        #: may hold.
        self._seen: int | None = None
        self._held: set[int] = set()
        self._timers: dict[str, asyncio.TimerHandle] = {}
        self.traffic = Traffic()
        super().__init__(size=None, title=None, **kwargs)
        self._size_info.set_physical_size(*PLACEHOLDER_SIZE, 1.0)
        self._final_canvas_init()

    # -- where it is shown -------------------------------------------------------

    @property
    def surface(self) -> Surface | None:
        """What shows this canvas now, or ``None``."""
        return self._surface

    @property
    def picture_number(self) -> int | None:
        """The number that placeholder cells name, inside tmux."""
        if self._last_number is None and self._numbers is not None:
            return self._numbers.pictures[0]
        return self._last_number

    def attach(self, surface: Surface) -> None:
        """Show the canvas on *surface*.  Call it with the loop running.

        Parameters
        ----------
        surface : Surface
            Has its size already.

        Raises
        ------
        RuntimeError
            If the canvas is shown somewhere already.
        """
        if self._surface is not None:
            raise RuntimeError("This canvas is shown already.")
        self._surface = surface
        self._numbers = surface.link.claim_numbers(self.on_answer)
        self.resized()
        self.listener.on_connected()

    def finish(self) -> bool:
        """Send no more pictures; return whether answers are still due.

        One that came after the terminal was given back would be typed at the
        shell.  `detach` ends this.
        """
        self._is_leaving = True
        # Without a number it is still being encoded, and need not be written.
        self._on_their_way = [s for s in self._on_their_way if s.number is not None]
        return bool(self._on_their_way)

    def detach(self) -> None:
        """Take the canvas off its surface and its pictures off the terminal."""
        if self._surface is None or self._numbers is None:
            return
        link = self._surface.link
        self._surface.write(link.graphics(delete(self._numbers.pictures)))
        link.release_numbers(self._numbers)
        self._surface = self._numbers = None
        self._last_number = self._seen = None
        self._held = set()
        self._stop_waiting()
        self._stop_timers()
        self._is_sent = self._is_exact = self._again = self._is_leaving = False
        self._refused_in_a_row = 0
        self.traffic = Traffic()

    def resized(self) -> None:
        """Take the surface's new size."""
        if self._surface is None:
            return
        place = self._surface.place()
        *_, width, height = self._surface.link.size()
        self._size_info.set_physical_size(
            max(1, place.columns) * width,
            max(1, place.rows) * height,
            self._surface.link.settings.pixel_ratio,
        )
        logical = self.get_logical_size()
        self.listener.on_resize(round(logical[0]), round(logical[1]))
        self._is_sent = False
        self.request_draw()
        self._go_on()

    def send_again(self) -> None:
        """Send the picture although it did not change.

        The terminal may have lost it, or it belongs somewhere else now.
        """
        if self._surface is None or self._is_closed or self._numbers is None:
            return
        link = self._surface.link
        if link.settings.layer == "cells":
            # Ends a picture of which only the first envelopes arrived.  The
            # terminal would take the next one for the rest of it.
            self._surface.write(link.graphics(delete([self._numbers.question])))
        if self._frame is None:
            self.request_draw()
            return
        self._again = True
        self._go_on()

    # -- input -------------------------------------------------------------------

    def submit_event(self, event: dict) -> None:
        super().submit_event(event)
        self.listener.on_input(event)
        # rendercanvas hands input over when it draws, and joins the moves in
        # between.  While a draw waits for the terminal that would leave a
        # brush or a dragged point with few positions.
        if self._draw_waits and "input" not in self._timers:
            self._start_timer("input", INPUT_INTERVAL_S, self._hand_over_input)

    def _hand_over_input(self) -> None:
        if self._draw_waits and not self._is_closed:
            self._process_events()

    # -- rendercanvas's side -----------------------------------------------------

    def request_draw(self, draw_function: Any = None) -> None:
        self._asked = True
        super().request_draw(draw_function)

    def _rc_get_present_info(self, present_methods: list[str]) -> dict | None:
        if "bitmap" in present_methods:
            return {"method": "bitmap", "formats": ["rgba-u8"]}
        return None

    def _rc_request_draw(self) -> None:
        self._draw_waits = True
        self._go_on()

    def _rc_force_paint(self) -> None: ...

    def _rc_request_paint(self) -> None: ...

    def _rc_set_logical_size(self, width: float, height: float) -> None: ...

    def _rc_get_closed(self) -> bool:
        return self._is_closed

    def _rc_close(self) -> None:
        if self._is_closed:
            return
        self._is_closed = True
        self.detach()
        self._stop_waiting()
        self._stop_timers()
        self._frame = None

    def _rc_present_bitmap(self, *, data: Any, format: str, **kwargs: Any) -> None:
        frame = np.asarray(data)
        surface = self._surface
        if self._is_closed or surface is None:
            return
        state = self.listener.frame_state()
        lossy = surface.link.settings.transport.lossy
        same = self._frame is not None and np.array_equal(frame, self._frame)
        if not same:
            self._frame = frame.copy()
            self._is_sent = self._is_exact = False
        if self._no_answer:
            # It was being drawn when the answers stopped; the next one sends it.
            self._again = self._again or not self._is_sent
            return
        if not lossy or state == "settled":
            self._send(exact=True)
            return
        # As text a picture costs link time: send the first one after a change,
        # and then only the last one, exactly.
        if state == "changing" or self._last_number is None:
            self._send(exact=False)
        elif not self._is_exact:
            self._start_timer("exact", EXACT_AFTER_S, self._send_exact)

    # -- sending -----------------------------------------------------------------

    def _can_send(self) -> bool:
        return (
            self._surface is not None
            and not self._is_closed
            and not self._is_leaving
            and not self._no_answer
            and len(self._on_their_way) < self._surface.link.settings.in_flight
            and not self._is_resizing()
        )

    def _is_resizing(self) -> bool:
        """Whether a picture has to wait for the window; then goes on by itself."""
        link = self._surface.link
        if link.settings.layer != "above":
            return False
        wait = RESIZE_QUIET_S - link.unchanged_for()
        if wait > 0:
            self._start_timer("resize", wait, self._go_on)
        return wait > 0

    def _go_on(self) -> None:
        """Do what the limit held up, if it can be done now."""
        if not self._can_send():
            return
        if self._draw_waits:
            self._draw_waits = self._asked = False
            self._stop_timer("input")
            self._time_to_draw()
        elif self._again and self._frame is not None:
            self._send(exact=self._is_exact)

    def _send_exact(self) -> None:
        """Nothing has changed for a while: send all colors of the last frame."""
        if self._is_exact or self._surface is None:
            return
        if self._asked or self._draw_waits or not self._can_send():
            self._start_timer("exact", EXACT_AFTER_S, self._send_exact)
        else:
            self._send(exact=True)

    def _send(self, *, exact: bool) -> None:
        """Send the last frame, unless the terminal has it like this already."""
        surface, frame = self._surface, self._frame
        if surface is None or frame is None:
            return
        if self._is_sent and not self._again and (self._is_exact or not exact):
            return
        settings = surface.link.settings
        transport = settings.transport
        exact = exact or not transport.lossy
        self._again, self._is_sent, self._is_exact = False, True, exact
        if exact:
            self._stop_timer("exact")
        else:
            self._start_timer("exact", EXACT_AFTER_S, self._send_exact)

        # Above the text, the picture would hide what is in front of it.
        covered = list(surface.covered()) if settings.layer == "above" else []
        if covered:
            frame = frame.copy()
            height, width = frame.shape[:2]
            for left, top, right, bottom in covered:
                columns = slice(round(left * width), round(right * width))
                frame[round(top * height) : round(bottom * height), columns, 3] = 0
        sent = _Sent()
        self._on_their_way.append(sent)
        quiet = settings.layer == "cells"
        options = {"exact": exact, "holes": bool(covered), "quiet": quiet}
        shape = frame.shape[:2]
        if transport.executor is None:
            parts, sent.block = transport.pack(frame, **options)
            self._write_picture(sent, parts, shape)
            return

        loop = self._rc_canvas_group.get_loop()

        def encode() -> None:
            try:
                result, error = transport.pack(frame, **options), None
            except Exception as problem:
                result, error = None, problem
            loop.call_soon_threadsafe(self._encoded, sent, shape, result, error)

        transport.executor.submit(encode)

    def _encoded(self, sent: _Sent, shape: tuple, result: Any, error: Any) -> None:
        if sent not in self._on_their_way:  # taken off the terminal meanwhile
            return
        if error is not None:
            self._on_their_way.remove(sent)
            self._is_sent = self._is_exact = False
            self._go_on()
            raise error
        if self._is_resizing():
            # It has the old size; the timer sends one of the new size.
            self._on_their_way.remove(sent)
            self._is_sent, self._again = False, True
            return
        self._write_picture(sent, result[0], shape)

    def _write_picture(self, sent: _Sent, parts: Parts, shape: tuple) -> None:
        surface, numbers = self._surface, self._numbers
        assert surface is not None and numbers is not None
        link, place = surface.link, surface.place()
        old, behind = self._last_number, []
        answer = number = self._next_number()
        keys = f"a=T,i={number},p=1,C=1"
        if link.settings.layer == "cells":
            enlarge = True
            keys = f"a=T,i={number},U=1,q=2"
            busy = {other.number for other in self._on_their_way}
            answer = next(n for n in numbers.answers if n not in busy)
            behind = [question(answer)]
        elif link.settings.layer == "above":
            self._held.add(number)
            keys += ",z=0"
            *_, width, height = link.size()
            # VS Code shows a picture of the right size sharper than an enlarged
            # one, so ask for that only when it is smaller.
            enlarge = shape != (place.rows * height, place.columns * width)
        else:
            enlarge = True
            keys += f",z={UNDER_BACKGROUNDS}"
            if old is not None and old != number:
                # Behind the new one, in the same write: pictures of one layer
                # are stacked by number, so the old one could hide it.
                behind = delete([old])
        if enlarge:
            keys += f",c={place.columns},r={place.rows}"
        self._last_number = number
        commands = link.graphics([*parts.commands(keys), *behind])
        if link.settings.layer == "cells":
            text = commands
        else:
            # The cursor is put back: the text side relies on where it is.
            text = f"\x1b7\x1b[{place.row};{place.column}H{commands}\x1b8"
        surface.write(text)
        if link.settings.layer == "cells" and number != old:
            # Painted after this write; until then they show the old picture,
            # which stays until its number comes round again.
            surface.repaint()
        sent.number, sent.written = answer, time.perf_counter()
        self.traffic = self.traffic._replace(
            encode_ms=1e3 * (sent.written - sent.started), size=len(text)
        )
        if "answer" not in self._timers:
            self._wait_for_answer()

    def _next_number(self) -> int:
        """The number for the next picture."""
        assert self._surface is not None and self._numbers is not None
        pictures = self._numbers.pictures
        if self._surface.link.settings.layer == "above":
            # VS Code removes a picture as soon as its number is used again,
            # before it has decoded the new one.  So take one that is neither
            # seen nor on its way; rather one that the terminal does not hold at
            # all, because a picture given up for lost may still appear.
            busy = {sent.number for sent in self._on_their_way} | {self._seen}
            free = [number for number in pictures if number not in busy]
            return next((n for n in free if n not in self._held), free[0])
        if self._last_number is None:
            return pictures[0]
        if not self._surface.link.settings.transport.lossy:
            # In shared memory a picture is one command, which replaces the old
            # one at once.
            return self._last_number
        at = pictures.index(self._last_number) + 1
        return pictures[at % len(pictures)]

    # -- answers -----------------------------------------------------------------

    def on_answer(self, number: int, message: str) -> None:
        """Take the terminal's answer to a picture or to the question.

        Parameters
        ----------
        number : int
            The picture's number, or the question's.
        message : str
            ``"OK"``, or what was wrong.
        """
        if self._surface is None or self._numbers is None:
            return
        if number == self._numbers.question:
            # Asked after the pictures, whose answers would have come first:
            # they were lost.
            if self._no_answer:
                self._stop_waiting()
                self.send_again()
            return
        at = next(
            (i for i, sent in enumerate(self._on_their_way) if sent.number == number),
            None,
        )
        if at is None:
            # One that a newer picture overtook, or that was given up for lost:
            # it must not stay in front of the newer one.
            if self._held and message == "OK" and number != self._seen:
                self._delete([number])
            return
        # The terminal answers in order, except that one that decodes several
        # pictures at once may swap two.  So those before this one are done too.
        arrived = self._on_their_way[: at + 1]
        del self._on_their_way[: at + 1]
        for sent in arrived:
            sent.release()
        self._no_answer = False
        now = time.perf_counter()
        traffic = self.traffic._replace(
            answer_ms=1e3 * (now - arrived[-1].written), waiting=False
        )
        if message == "OK":
            self._refused_in_a_row = 0
            self._stop_timer("refused")
            self.traffic = traffic._replace(shown=traffic.shown + len(arrived))
            if self._held:
                self._seen = number
                late = {sent.number for sent in [*arrived[:-1], *self._on_their_way]}
                self._delete(self._held - late - {number})
        else:
            self._held.discard(number)
            self.traffic = traffic._replace(refused=traffic.refused + 1)
            # One that was on its way at the last refusal is part of that try.
            if arrived[-1].written > self._refused_at:
                self._refused_at = now
                wait = REFUSED_S[min(self._refused_in_a_row, len(REFUSED_S) - 1)]
                self._refused_in_a_row += 1
                self._start_timer("refused", wait, self.send_again)
        self._wait_for_answer()
        self._go_on()

    def _delete(self, numbers: Iterable[int]) -> None:
        numbers = list(numbers)
        self._held.difference_update(numbers)
        if numbers and self._surface is not None:
            self._surface.write(self._surface.link.graphics(delete(numbers)))

    def _wait_for_answer(self) -> None:
        """Give the oldest picture on its way, if any, its time from now on."""
        self._stop_timer("answer")
        if self._on_their_way and self._on_their_way[0].number is not None:
            self._start_timer(
                "answer", ANSWER_TIMEOUT_S, self._ask_whether_there, ANSWER_TIMEOUT_S
            )

    def _ask_whether_there(self, waited: float) -> None:
        """Ask whether the terminal is there; send no picture until it answers.

        The pictures may still be on their way, so their shared memory stays.
        """
        if self._surface is None or self._numbers is None or self._is_leaving:
            return
        self._no_answer = True
        self.traffic = self.traffic._replace(waiting=True)
        commands = [question(self._numbers.question)]
        self._surface.write(self._surface.link.graphics(commands))
        in_tmux = self._surface.link.settings.layer == "cells"
        wait = ASK_AGAIN_IN_TMUX_S if in_tmux else min(ASK_AGAIN_S, 2 * waited)
        self._start_timer("answer", wait, self._ask_whether_there, wait)

    def _stop_waiting(self) -> None:
        """Give up what is on its way."""
        for sent in self._on_their_way:
            sent.release()
        self._on_their_way = []
        self._no_answer = False
        self.traffic = self.traffic._replace(waiting=False)
        self._stop_timer("answer")

    # -- timers ------------------------------------------------------------------

    def _start_timer(self, name: str, seconds: float, callback: Any, *args) -> None:
        """Call *callback* later, in place of what *name* was to call."""
        self._stop_timer(name)

        def run() -> None:
            self._timers.pop(name, None)
            callback(*args)

        loop = self._rc_canvas_group.get_loop().asyncio_loop
        self._timers[name] = loop.call_later(seconds, run)

    def _stop_timer(self, name: str) -> None:
        timer = self._timers.pop(name, None)
        if timer is not None:
            timer.cancel()

    def _stop_timers(self) -> None:
        for name in list(self._timers):
            self._stop_timer(name)
