"""napari plugin contract tests.

These check how napari *introspects* the widget, not how it renders -- no QApplication, no
display. The one that matters is the viewer-injection signature: get it wrong and the plugin
imports fine, appears in the menu, and only fails when a user clicks it.
"""

import inspect
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

napari = pytest.importorskip("napari", reason="needs the [napari] extra")

from cellsam3.napari_plugin._widget import CellSAM3Widget  # noqa: E402


def test_viewer_annotation_is_the_class_not_a_string():
    """Regression: `from __future__ import annotations` in _widget.py turned this into the
    string "napari.Viewer". napari matches the raw annotation against the Viewer class or a
    short list of exact strings that does NOT include "napari.Viewer", so it injected nothing
    and Plugins -> CellSAM3 raised
    `TypeError: __init__() missing 1 required positional argument: 'viewer'`.
    """
    param = inspect.signature(CellSAM3Widget.__init__).parameters["viewer"]
    assert not isinstance(param.annotation, str), (
        f"viewer annotation is the string {param.annotation!r}; napari will not inject the "
        "viewer. Do not add `from __future__ import annotations` to _widget.py."
    )
    assert param.annotation is napari.viewer.Viewer


def test_napari_would_inject_the_viewer():
    """Ask napari itself, rather than reimplementing its rule."""
    qnpe2 = pytest.importorskip(
        "napari._qt._qplugins._qnpe2", reason="napari Qt internals unavailable"
    )
    get_param = getattr(qnpe2, "_get_widget_viewer_param", None)
    if get_param is None:  # pragma: no cover - private API moved
        pytest.skip("napari._get_widget_viewer_param not present in this napari")
    assert get_param(CellSAM3Widget, "CellSAM3") == "viewer"


def test_manifest_points_at_the_widget():
    """The npe2 manifest's python_name must actually resolve."""
    from pathlib import Path

    import yaml

    manifest = yaml.safe_load(
        (Path(CellSAM3Widget.__module__.split(".")[0]) and
         Path(inspect.getfile(CellSAM3Widget)).parent.parent / "napari.yaml").read_text()
    )
    cmd = manifest["contributions"]["commands"][0]
    module, _, obj = cmd["python_name"].partition(":")
    mod = __import__(module, fromlist=[obj])
    assert getattr(mod, obj) is CellSAM3Widget
