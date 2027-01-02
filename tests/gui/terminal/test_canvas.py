"""The terminal canvas against a fake terminal.  No GPU and no Textual."""

from __future__ import annotations

import asyncio
import gc
import weakref

import numpy as np
import pytest

from cellier.gui.terminal import _canvas, _shared_memory
from cellier.gui.terminal._canvas import Place, TextualTerminalRenderCanvas
from cellier.render._canvas_listener import SILENT_LISTENER
from tests.gui.terminal._fake_terminal import (
    GHOSTTY,
    GHOSTTY_OVER_SSH,
    VSCODE,
    FakeLink,
    FakeSurface,
    FakeTerminal,
)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Wait a tenth of what the canvas waits for people and terminals."""
    monkeypatch.setattr(_canvas, "EXACT_AFTER_S", 0.05)
    monkeypatch.setattr(_canvas, "ANSWER_TIMEOUT_S", 0.1)
    monkeypatch.setattr(_canvas, "ASK_AGAIN_S", 0.1)
    monkeypatch.setattr(_canvas, "REFUSED_S", (0.0, 0.05, 0.1))
    monkeypatch.setattr(_canvas, "RESIZE_QUIET_S", 0.1)


@pytest.fixture(autouse=True)
def no_shared_memory_left():
    yield
    prefix = _shared_memory._prefix()
    left = [i for i in range(64) if _shared_memory.remove(f"{prefix}_{i:x}")]
    assert not left


class Shown:
    """A canvas on a fake terminal, with a picture that a test can change."""

    def __init__(self, answers=GHOSTTY, *, answering=True, place=None, **options):
        self.terminal = FakeTerminal(answers=answering)
        loop = asyncio.get_running_loop()
        self.link = FakeLink(self.terminal, answers, loop, **options)
        self.surface = FakeSurface(self.link, *([place] if place else []))
        self.state = "changing"
        self.events: list = []
        self.canvas = TextualTerminalRenderCanvas(max_fps=500)
        self.canvas.listener = SILENT_LISTENER._replace(
            frame_state=lambda: self.state,
            on_resize=lambda *size: self.events.append(("resize", *size)),
            on_connected=lambda: self.events.append("connected"),
        )
        self.drawn = 0
        self.value = 0
        self.context = self.canvas.get_bitmap_context()
        self.canvas.request_draw(self._draw)

    def _draw(self) -> None:
        self.drawn += 1
        width, height = self.canvas.get_physical_size()
        frame = np.full((height, width, 4), 255, np.uint8)
        # More than 64 colors, so that few of them are not exact.
        frame[..., 0] = np.linspace(0, 255, width).astype(np.uint8)
        frame[..., 1] = np.linspace(0, 255, height).astype(np.uint8)[:, None]
        frame[..., 2] = self.value
        self.frame = frame
        self.context.set_bitmap(frame)

    def attach(self) -> Shown:
        self.canvas.attach(self.surface)
        return self

    def change(self) -> None:
        self.value += 1
        self.canvas.request_draw()

    def is_exact(self) -> bool:
        return np.array_equal(self.terminal.last, self.frame)


async def until(condition, seconds: float = 3.0) -> None:
    for _ in range(int(seconds / 0.005)):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("It did not happen.")


async def test_it_draws_nothing_until_it_is_shown():
    shown = Shown()
    await asyncio.sleep(0.1)
    assert shown.drawn == 0
    assert shown.canvas.get_physical_size() == (600, 600)

    shown.attach()

    # The size first: what is planned on connecting is planned for it.
    assert shown.events == [("resize", 60, 60), "connected"]
    await until(lambda: shown.terminal.received)
    assert shown.canvas.get_physical_size() == (120, 120)
    assert shown.canvas.get_pixel_ratio() == 2
    shown.canvas.close()


async def test_shared_memory_is_always_exact_and_keeps_its_number():
    shown = Shown(place=Place(3, 5, 12, 6)).attach()
    for count in range(1, 4):
        await until(lambda count=count: shown.canvas.traffic.shown == count)
        assert shown.is_exact()
        shown.change()
    keys = [keys for keys, _ in shown.terminal.received[:3]]
    assert {key["i"] for key in keys} == {"1"}
    assert keys[0]["at"] == (3, 5)
    assert (keys[0]["c"], keys[0]["r"]) == ("12", "6")
    assert int(keys[0]["z"]) < 0
    shown.canvas.close()


async def test_as_text_a_change_has_few_colors_and_then_all():
    shown = Shown(GHOSTTY_OVER_SSH).attach()
    await until(lambda: len(shown.terminal.received) == 1)
    first = shown.terminal.last
    assert len(np.unique(first.reshape(-1, 4), axis=0)) <= 64
    assert np.abs(first.astype(int) - shown.frame).mean() < 20

    await until(lambda: len(shown.terminal.received) == 2)
    assert shown.is_exact()
    assert shown.drawn == 1, "the exact picture needs no second frame"

    # A new number each time, and the old picture goes with the new one.
    assert [keys["i"] for keys, _ in shown.terminal.received] == ["1", "2"]
    assert list(shown.terminal.pictures) == [2]
    await asyncio.sleep(0.15)
    assert len(shown.terminal.received) == 2
    shown.canvas.close()


async def test_while_it_settles_only_the_first_and_the_last_frame_are_sent():
    shown = Shown(GHOSTTY_OVER_SSH).attach()
    await until(lambda: shown.terminal.received)
    shown.state = "settling"
    for _ in range(4):
        drawn = shown.drawn
        shown.change()
        await until(lambda drawn=drawn: shown.drawn > drawn)
    assert len(shown.terminal.received) == 1
    shown.state = "settled"
    shown.change()
    await until(lambda: len(shown.terminal.received) == 2)
    assert shown.is_exact()
    shown.canvas.close()


async def test_a_picture_that_stops_settling_is_sent_exactly_anyway():
    shown = Shown(GHOSTTY_OVER_SSH).attach()
    await until(lambda: shown.terminal.received)
    shown.state = "settling"
    shown.change()
    await until(lambda: len(shown.terminal.received) == 2)
    assert shown.is_exact()
    shown.canvas.close()


async def test_the_same_picture_is_not_sent_twice():
    shown = Shown().attach()
    await until(lambda: shown.canvas.traffic.shown == 1)
    shown.canvas.request_draw()
    await until(lambda: shown.drawn == 2)
    await asyncio.sleep(0.05)
    assert len(shown.terminal.received) == 1
    shown.canvas.send_again()
    await until(lambda: len(shown.terminal.received) == 2)
    assert shown.drawn == 2
    shown.canvas.close()


@pytest.mark.parametrize("limit", [1, 2, 3])
async def test_no_more_pictures_are_on_their_way_than_allowed(limit):
    shown = Shown(answering=False, in_flight=limit).attach()
    for _ in range(40):
        shown.change()
        await asyncio.sleep(0.002)
    assert len(shown.terminal.received) == limit

    # The next answer lets the newest through, not the ones in between.
    shown.terminal.answer(1)
    await until(lambda: len(shown.terminal.received) == limit + 1)
    assert shown.terminal.last[0, 0, 2] == shown.value
    shown.terminal.answers = True
    shown.terminal.answer()
    shown.canvas.close()


async def test_input_is_handed_over_while_a_picture_waits():
    shown = Shown(answering=False).attach()
    await until(lambda: shown.terminal.received)
    moves = []
    shown.canvas.add_event_handler(
        lambda event: moves.append(event["x"]), "pointer_move"
    )
    shown.change()
    await asyncio.sleep(0.02)
    for x in range(10):
        shown.canvas.submit_event(
            {"event_type": "pointer_move", "x": x, "y": 0, "buttons": (1,)}
        )
        await asyncio.sleep(0.02)
        if shown.canvas.traffic.waiting:
            break
    assert shown.drawn == 1
    # Alone each, or two joined: not all in one.
    assert len(moves) >= 4
    shown.canvas.close()


async def test_a_lost_answer_does_not_stop_it():
    shown = Shown(answering=False).attach()
    await until(lambda: shown.terminal.received)
    shown.terminal.waiting.clear()

    await until(lambda: shown.terminal.questions >= 2)
    assert shown.canvas.traffic.waiting
    assert len(shown.terminal.received) == 1, "nothing is sent to it meanwhile"
    shown.change()

    shown.terminal.answers = True
    shown.terminal.answer()
    await until(lambda: shown.canvas.traffic.shown >= 1)
    await until(lambda: shown.terminal.last[0, 0, 2] == shown.value)
    assert not shown.canvas.traffic.waiting
    shown.canvas.close()


async def test_a_frame_drawn_when_the_answers_stop_is_sent_later():
    shown = Shown(answering=False, in_flight=2).attach()
    await until(lambda: shown.terminal.questions >= 1)
    frame = shown.frame.copy()
    frame[..., 2] = 99
    shown.canvas._rc_present_bitmap(data=frame, format="rgba-u8")
    assert len(shown.terminal.received) == 1
    shown.terminal.answers = True
    shown.terminal.answer(1)
    await until(lambda: shown.terminal.last[0, 0, 2] == 99)
    shown.canvas.close()


async def test_a_late_answer_is_enough():
    shown = Shown(answering=False).attach()
    await until(lambda: shown.terminal.questions >= 1)
    shown.terminal.answers = True
    shown.terminal.answer()
    await until(lambda: not shown.canvas.traffic.waiting)
    assert shown.canvas.traffic.shown == 1
    shown.change()
    await until(lambda: shown.canvas.traffic.shown == 2)
    shown.canvas.close()


async def test_a_refused_picture_is_tried_again_but_not_all_the_time():
    shown = Shown()
    shown.terminal.message = "ENOMEM: no room"
    shown.attach()
    await asyncio.sleep(0.3)
    tries = len(shown.terminal.received)
    assert 3 <= tries <= 7
    assert shown.drawn == 1

    shown.terminal.message = "OK"
    await until(lambda: shown.canvas.traffic.shown == 1)
    assert shown.is_exact()
    await asyncio.sleep(0.15)
    assert shown.canvas.traffic.shown == 1
    shown.canvas.close()


async def test_a_resize_sends_a_picture_of_the_new_size():
    shown = Shown().attach()
    await until(lambda: shown.canvas.traffic.shown == 1)
    shown.surface.at = Place(1, 1, 20, 5)
    shown.canvas.resized()
    assert shown.events[-1] == ("resize", 100, 50)
    await until(lambda: shown.canvas.traffic.shown == 2)
    assert shown.terminal.last.shape == (100, 200, 4)
    shown.canvas.close()


async def _resize_in_steps(shown: Shown, steps: int) -> None:
    for step in range(1, steps + 1):
        rows, columns = 24 + step, 80 + step
        shown.link.size = lambda size=(rows, columns, 10, 20): size
        shown.surface.at = Place(1, 1, 12 + step, 6)
        shown.canvas.resized()
        shown.change()
        await asyncio.sleep(0.03)


async def test_above_the_text_no_picture_is_sent_while_the_window_is_resized():
    """One would stop VS Code's terminal for good."""
    shown = Shown(VSCODE).attach()
    shown.state = "settled"
    await until(lambda: shown.canvas.traffic.shown and shown.is_exact())
    sent = len(shown.terminal.received)
    await _resize_in_steps(shown, 8)
    assert len(shown.terminal.received) == sent
    await until(lambda: len(shown.terminal.received) > sent)
    assert shown.terminal.received[sent][1].shape[:2] == (120, 200)
    await until(shown.is_exact)
    shown.canvas.close()


async def test_above_the_text_a_picture_encoded_during_a_resize_is_dropped():
    shown = Shown(VSCODE).attach()
    shown.state = "settled"
    await until(lambda: shown.canvas.traffic.shown and shown.is_exact())
    sent = len(shown.terminal.received)

    def draw() -> None:
        # Nothing tells the canvas; it looks for itself before it writes.
        shown.link.size = lambda: (30, 80, 10, 20)
        shown._draw()

    shown.value, drawn = 1, shown.drawn
    shown.canvas.request_draw(draw)
    await until(lambda: shown.drawn > drawn)
    await asyncio.sleep(0.05)
    assert len(shown.terminal.received) == sent
    await until(lambda: len(shown.terminal.received) > sent)
    await until(shown.is_exact)
    shown.canvas.close()


async def test_under_the_text_pictures_follow_a_resize():
    shown = Shown().attach()
    await until(lambda: shown.canvas.traffic.shown == 1)
    sent = len(shown.terminal.received)
    await _resize_in_steps(shown, 4)
    assert len(shown.terminal.received) >= sent + 3
    shown.canvas.close()


async def test_above_the_text_the_old_picture_stays_until_the_new_one_is_there():
    shown = Shown(VSCODE, answering=False, in_flight=1).attach()
    await until(lambda: shown.terminal.received)
    shown.terminal.answer()
    await until(lambda: len(shown.terminal.received) == 2)  # the exact one
    assert len(shown.terminal.pictures) == 2
    assert not any("c" in keys for keys, _ in shown.terminal.received)
    shown.terminal.answer()
    await until(lambda: len(shown.terminal.pictures) == 1)
    assert shown.canvas.get_pixel_ratio() == 1
    shown.canvas.close()


async def test_above_the_text_no_number_in_use_is_used_again():
    shown = Shown(VSCODE, answering=False, in_flight=3).attach()
    for _ in range(12):
        shown.change()
        busy = len(shown.terminal.waiting)
        await until(lambda busy=busy: len(shown.terminal.waiting) > busy)
        on_their_way = [number for number, _ in shown.terminal.waiting]
        assert shown.canvas._seen not in on_their_way
        assert len(set(on_their_way)) == len(on_their_way)
        if len(on_their_way) == 3:
            shown.terminal.answer(1)
            await asyncio.sleep(0.01)
    shown.canvas.close()


async def test_above_the_text_numbers_given_up_for_lost_run_out_last():
    shown = Shown(VSCODE, answering=False, in_flight=3).attach()
    terminal = shown.terminal

    async def send_three() -> list[int]:
        for count in range(1, 4):
            shown.change()
            await until(lambda count=count: len(terminal.waiting) >= count)
        return [number for number, _ in terminal.waiting[:3]]

    await send_three()
    terminal.waiting.clear()
    await until(lambda: terminal.questions >= 1)
    terminal.answer(1)
    await until(lambda: not shown.canvas.traffic.waiting)
    terminal.waiting.clear()
    numbers = [int(keys["i"]) for keys, _ in terminal.received[3:]]
    for _ in range(3 - len(numbers)):
        shown.change()
        count = len(terminal.received)
        await until(lambda count=count: len(terminal.received) > count)
    numbers = [int(keys["i"]) for keys, _ in terminal.received[3:6]]
    assert len(set(numbers)) == 3
    shown.canvas.close()


async def test_above_the_text_it_leaves_out_what_is_covered():
    shown = Shown(VSCODE)
    shown.surface.in_front = [(0.5, 0.0, 1.0, 0.5)]
    shown.attach()
    await until(lambda: len(shown.terminal.received) == 2)
    for _, picture in shown.terminal.received:
        height, width = picture.shape[:2]
        alpha = picture[..., 3]
        assert not alpha[: height // 2, width // 2 :].any()
        assert alpha[height // 2 :].all()
        assert alpha[:, : width // 2].all()
    assert np.array_equal(
        shown.terminal.last[height // 2 :], shown.frame[height // 2 :]
    )
    shown.canvas.close()


async def test_a_smaller_frame_is_enlarged():
    shown = Shown(VSCODE).attach()
    await until(lambda: shown.terminal.received)
    shown.canvas._size_info.set_physical_size(60, 60, 0.5)
    shown.change()
    await until(lambda: shown.terminal.last.shape == (60, 60, 4))
    keys = shown.terminal.received[-1][0]
    assert (keys["c"], keys["r"]) == ("12", "6")
    shown.canvas.close()


async def test_two_canvases_share_a_terminal():
    one = Shown().attach()
    two = TextualTerminalRenderCanvas(max_fps=500)
    context = two.get_bitmap_context()
    two.request_draw(
        lambda: context.set_bitmap(
            np.full((*two.get_physical_size()[::-1], 4), 7, np.uint8)
        )
    )
    two.attach(FakeSurface(one.link, Place(8, 1, 12, 6)))
    await until(lambda: two.traffic.shown == 1 and one.canvas.traffic.shown == 1)
    assert sorted(one.terminal.pictures) == [1, 5]
    assert (one.terminal.pictures[5][1] == 7).all()

    two.close()
    assert sorted(one.terminal.pictures) == [1]
    one.change()
    await until(lambda: one.canvas.traffic.shown == 2)
    one.canvas.close()
    assert not one.terminal.pictures


@pytest.mark.parametrize("answers", [GHOSTTY, GHOSTTY_OVER_SSH, VSCODE])
async def test_it_moves_to_another_terminal_while_pictures_are_on_their_way(answers):
    shown = Shown(answers, answering=False).attach()
    await until(lambda: shown.terminal.received)
    shown.change()
    shown.canvas.detach()
    assert not shown.terminal.pictures
    shown.terminal.answer()  # late, and for nobody
    drawn = shown.drawn
    shown.change()
    await asyncio.sleep(0.05)
    assert shown.drawn <= drawn + 1

    second = FakeTerminal()
    link = FakeLink(second, answers, asyncio.get_running_loop())
    shown.canvas.attach(FakeSurface(link))
    await until(lambda: second.received and second.last[0, 0, 2] == shown.value)
    shown.canvas.close()
    assert not second.pictures


async def test_it_can_be_shown_once_at_a_time():
    shown = Shown().attach()
    with pytest.raises(RuntimeError, match="shown already"):
        shown.canvas.attach(shown.surface)
    shown.canvas.close()
    shown.canvas.close()


async def test_a_closed_canvas_is_freed():
    shown = Shown(GHOSTTY_OVER_SSH).attach()
    terminal = shown.terminal
    await until(lambda: terminal.received)
    canvas = weakref.ref(shown.canvas)
    shown.canvas.close()
    shown.terminal.link = None
    del shown
    await asyncio.sleep(0.2)
    gc.collect()
    assert canvas() is None


def test_it_goes_on_when_its_loop_runs_a_second_time():
    """A script runs the loop once for each time it shows the viewer."""
    from cellier.gui.terminal._loop import viewer_loop

    loop = viewer_loop()
    assert viewer_loop() is loop
    canvas = TextualTerminalRenderCanvas(max_fps=500)
    context = canvas.get_bitmap_context()
    value = 0

    def draw() -> None:
        size = canvas.get_physical_size()[::-1]
        context.set_bitmap(np.full((*size, 4), value, np.uint8))

    canvas.request_draw(draw)
    for value in (1, 2):
        terminal = FakeTerminal()

        async def show(terminal=terminal) -> None:
            link = FakeLink(terminal, GHOSTTY, asyncio.get_running_loop())
            canvas.attach(FakeSurface(link))
            await until(lambda: canvas.traffic.shown == 1)
            canvas.detach()

        loop.run_until_complete(show())
        assert (terminal.last == value).all()
        assert not canvas.get_closed()
    canvas.close()
    loop.run_until_complete(asyncio.sleep(0.2))
