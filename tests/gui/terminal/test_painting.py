"""A brush stroke through a terminal paints what it does in the other toolkits."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label

from tests.gui import _painted_stroke
from tests.gui._painted_stroke import RATIO, SHAPE, SIZE, STROKE, expected
from tests.gui.terminal._program import OuterTerminal, python

ROWS, COLUMNS, CELL = 30, 100, (10, 20)


def test_a_stroke_paints_the_stored_voxels(tmp_path):
    out = tmp_path / "painted.json"
    argv = python(Path(_painted_stroke.__file__), str(out))
    terminal = OuterTerminal(argv, rows=ROWS, columns=COLUMNS, cell=CELL)
    try:
        assert terminal.settle() is not None, terminal.text[-2000:]
        points = [(x * RATIO / CELL[0], y * RATIO / CELL[1]) for x, y in STROKE]
        # Slower than the frames, or moves between two of them become one.
        terminal.drag(points, pause=0.045)
        time.sleep(0.3)
        # Hovering after the stroke paints nothing.
        for column in range(20, 60, 4):
            terminal.mouse(35, column, 5)
        terminal.settle()
        terminal.type("q")
        assert terminal.finish() == 0
    finally:
        terminal.close()

    told = json.loads(out.read_text())
    assert told["size"] == list(SIZE)
    painted = np.zeros(SHAPE, bool)
    painted[tuple(np.asarray(told["painted"]).T)] = True
    assert label(painted[0], np.ones((3, 3)))[1] == 1, "the stroke is in pieces"
    # A busy machine can still join two moves, which cuts a corner.
    near = np.ones((1, 3, 3))
    assert not (painted & ~binary_dilation(expected(), near)).any()
    assert not (expected() & ~binary_dilation(painted, near)).any()
