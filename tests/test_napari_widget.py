"""Exercise the installed widget and its background-worker callbacks in real napari."""

import os
import sys
import threading
import time
from unittest.mock import create_autospec

import numpy as np
import pytest

import cellsam3

pytest.importorskip("napari")
pytest.importorskip("qtpy.QtWidgets")

import napari
from qtpy.QtWidgets import QApplication


@pytest.fixture
def panel():
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        pytest.skip("a display is required for napari; use xvfb-run on a headless host")
    viewer = napari.Viewer(show=False)
    try:
        _, widget = viewer.window.add_plugin_dock_widget("cellsam3", "Segment an image")
        yield viewer, widget
    finally:
        viewer.close()


def run_widget(widget):
    widget.button.click()
    assert not widget.button.isEnabled()
    deadline = time.monotonic() + 20
    while not widget.button.isEnabled():
        QApplication.processEvents()
        if time.monotonic() > deadline:
            pytest.fail("segmentation worker timed out")
        time.sleep(0.01)


def test_small_and_tiled_images_use_public_api(panel, monkeypatch):
    viewer, widget = panel
    loader = create_autospec(cellsam3.load_model, return_value=object())
    monkeypatch.setattr(cellsam3, "load_model", loader)

    def segment(model, image, text_prompt, cell_diameter):
        assert threading.current_thread() is not threading.main_thread()
        return np.ones(image.shape[:2], dtype=np.int32)

    predict = create_autospec(cellsam3.segment, side_effect=segment)
    monkeypatch.setattr(cellsam3, "segment", predict)
    for shape in [(32, 32), (64, 1100, 4)]:
        image = np.zeros(shape, dtype="uint8")
        source = viewer.add_image(
            image, rgb=len(shape) == 3, scale=(2, 3), translate=(4, 5)
        )
        widget.prompt.setCurrentText("nuclear")
        widget.diameter.setValue(80)
        run_widget(widget)
        assert widget.status.text() == "Segmentation complete."
        labels = viewer.layers.selection.active
        assert isinstance(labels, napari.layers.Labels)
        assert labels.data.shape == shape[:2]
        assert labels.data.dtype == np.int32
        np.testing.assert_array_equal(
            labels.data_to_world((1, 2)), source.data_to_world((1, 2))
        )
        model, data = predict.call_args.args
        assert model is loader.return_value
        assert data.shape == (image.shape[:2] + (3,) if len(shape) == 3 else shape)
        assert predict.call_args.kwargs == {
            "text_prompt": "nuclear",
            "cell_diameter": 80,
        }
    assert predict.call_count == 2
    loader.assert_called_once_with()


def test_invalid_selection_and_retry_after_error(panel, monkeypatch):
    viewer, widget = panel
    viewer.add_image(np.zeros((4, 16, 16)), rgb=False)
    widget.button.click()
    assert "2D image" in widget.status.text()
    loader = create_autospec(
        cellsam3.load_model,
        side_effect=[ValueError("checkpoint unavailable"), object()],
    )
    monkeypatch.setattr(cellsam3, "load_model", loader)
    predict = create_autospec(
        cellsam3.segment, return_value=np.zeros((16, 16), dtype=np.int32)
    )
    monkeypatch.setattr(cellsam3, "segment", predict)
    viewer.add_image(np.zeros((16, 16)))
    run_widget(widget)
    assert "checkpoint unavailable" in widget.status.text()
    predict.assert_not_called()
    run_widget(widget)
    assert widget.status.text() == "Segmentation complete."
    assert predict.call_args.kwargs["cell_diameter"] == "auto"
