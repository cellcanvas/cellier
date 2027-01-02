"""What ``run_qt``, ``show_qt``, ``show_notebook`` and ``run`` refuse and choose.

Showing viewers for real is in ``test_show_again.py``.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from cellier.convenience import _run, guess_gui, run, run_qt, show_notebook, show_qt
from cellier.convenience._launch import _resolve_qt_window
from cellier.convenience.layout._spec import Layout


@pytest.mark.parametrize(
    ("function", "gui", "right_one"),
    [
        (run_qt, "anywidget", r"show_notebook\(\)"),
        (show_qt, "anywidget", r"show_notebook\(\)"),
        (show_notebook, "qt", r"run_qt\(\) or show_qt\(\)"),
    ],
)
def test_a_viewer_of_another_gui_is_refused_with_the_right_function(
    function, gui, right_one
):
    with pytest.raises(ValueError, match=right_one):
        function(SimpleNamespace(gui=gui), object())


def test_show_qt_in_a_script_names_run_qt(monkeypatch):
    """Nothing runs a loop here, so the window would never be drawn."""
    pytest.importorskip("PySide6")
    monkeypatch.setattr("PySide6.QtWidgets.QApplication.instance", lambda: None)
    monkeypatch.setitem(sys.modules, "IPython", None)
    with pytest.raises(RuntimeError, match=r"run_qt\(\)"):
        show_qt(SimpleNamespace(gui="qt"), object())


def test_show_qt_in_a_script_knows_an_application_that_cellier_made(monkeypatch, qapp):
    """Building a canvas widget makes one, and nobody else would run it."""
    from cellier.convenience._launch import MADE_BY_CELLIER

    monkeypatch.setitem(sys.modules, "IPython", None)
    qapp.setProperty(MADE_BY_CELLIER, True)
    try:
        with pytest.raises(RuntimeError, match=r"run_qt\(\)"):
            show_qt(SimpleNamespace(gui="qt"), object())
    finally:
        qapp.setProperty(MADE_BY_CELLIER, None)


def test_show_qt_refuses_marimo(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setattr("cellier.convenience._hosts._marimo_running", lambda: True)
    with pytest.raises(RuntimeError, match=r"show_notebook\(\)"):
        show_qt(SimpleNamespace(gui="qt"), object())


def _ipython(monkeypatch, **shell):
    """Pretend to be in IPython, with *shell*'s attributes."""
    shell = SimpleNamespace(**shell)
    monkeypatch.setitem(
        sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: shell)
    )


def test_show_qt_in_jupyter_refuses_gui_qt(monkeypatch, qapp):
    _ipython(monkeypatch, kernel=SimpleNamespace(eventloop=object()))
    with pytest.raises(RuntimeError, match="Turn %gui off"):
        show_qt(SimpleNamespace(gui="qt"), object())


def test_show_qt_at_a_prompt_turns_gui_qt_on_once(monkeypatch, qapp):
    from cellier.convenience._launch import _join_the_hosts_loop

    asked = []
    _ipython(monkeypatch, active_eventloop=None, enable_gui=asked.append)
    _join_the_hosts_loop()
    assert asked == ["qt"]

    _ipython(monkeypatch, active_eventloop="qt", enable_gui=asked.append)
    _join_the_hosts_loop()
    assert asked == ["qt"]


def test_show_qt_at_a_prompt_refuses_another_gui(monkeypatch, qapp):
    _ipython(monkeypatch, active_eventloop="asyncio")
    with pytest.raises(RuntimeError, match="%gui asyncio is on"):
        show_qt(SimpleNamespace(gui="qt"), object())


def test_sidecar_requires_the_jupyter_host():
    pytest.importorskip("marimo")
    # Raises before any rendering happens.
    with pytest.raises(RuntimeError, match="requires the Jupyter host"):
        show_notebook(
            SimpleNamespace(gui="anywidget"), object(), host="marimo", sidecar=True
        )


def test_resolve_qt_window_passthrough():
    window = object()
    assert _resolve_qt_window(window, SimpleNamespace()) is window


def test_a_window_cellier_made_cannot_be_shown_again():
    window = SimpleNamespace(_cellier_torn_down=True)
    with pytest.raises(RuntimeError, match="Pass the Layout"):
        _resolve_qt_window(window, SimpleNamespace())


def test_resolve_qt_window_renders_layout(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(
        "cellier.convenience.layout._qt_renderer.render_qt",
        lambda layout, viewer: sentinel,
    )
    layout = Layout(center=object())
    assert _resolve_qt_window(layout, SimpleNamespace()) is sentinel


@pytest.mark.parametrize(
    ("gui", "here", "qt_runs", "shown_by"),
    [
        ("anywidget", "notebook", False, "show_notebook"),
        ("anywidget", "prompt", False, None),
        ("anywidget", "script", False, None),
        ("qt", "notebook", False, "show_qt"),
        ("qt", "prompt", False, "show_qt"),
        ("qt", "script", False, "run_qt"),
        ("qt", "script", True, "show_qt"),
        ("offscreen", "script", False, None),
    ],
)
def test_run_chooses_by_the_gui_and_the_place(
    monkeypatch, gui, here, qt_runs, shown_by
):
    for name in ("run_qt", "show_qt", "show_notebook"):
        monkeypatch.setattr(
            _run, name, lambda viewer, layout, name=name, **options: (name, options)
        )
    monkeypatch.setattr(_run, "where", lambda: here)
    monkeypatch.setattr(_run, "_qt_is_running", lambda: qt_runs)
    viewer = SimpleNamespace(gui=gui)
    if shown_by is None:
        with pytest.raises(RuntimeError, match=rf"gui='{gui}' cannot be shown"):
            run(viewer, object())
    else:
        assert run(viewer, object(), fit="none") == (shown_by, {"fit": "none"})


@pytest.mark.parametrize(
    ("here", "gui"), [("notebook", "anywidget"), ("prompt", "qt"), ("script", "qt")]
)
def test_guess_gui(monkeypatch, here, gui):
    monkeypatch.setattr(_run, "where", lambda: here)
    assert guess_gui() == gui


def test_where(monkeypatch):
    monkeypatch.delitem(sys.modules, "marimo", raising=False)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    assert _run.where() == "script"
    _ipython(monkeypatch, kernel=object())
    assert _run.where() == "notebook"
    monkeypatch.setitem(
        sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: None)
    )
    assert _run.where() == "script"
    monkeypatch.setitem(
        sys.modules, "marimo", SimpleNamespace(running_in_notebook=lambda: True)
    )
    assert _run.where() == "notebook"
