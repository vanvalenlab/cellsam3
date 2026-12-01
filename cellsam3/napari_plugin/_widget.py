"""Local v6 segmentation of a two-dimensional napari image layer."""

from napari.layers import Image
from napari.qt.threading import create_worker
from qtpy.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QWidget,
)

import cellsam3


class SegmentationWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.model = None
        self.worker = None

        self.prompt = QComboBox()
        self.prompt.addItems(["wholecell", "nuclear"])
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0, 1_000_000)
        self.diameter.setSpecialValueText("Auto")
        self.button = QPushButton("Segment selected image")
        self.button.clicked.connect(self._start)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout = QFormLayout(self)
        layout.addRow("Prompt", self.prompt)
        layout.addRow("Cell diameter (px)", self.diameter)
        layout.addRow(self.button)
        layout.addRow(self.status)

    def _start(self):
        layer = self.viewer.layers.selection.active
        if not isinstance(layer, Image) or layer.ndim != 2 or layer.multiscale:
            self.status.setText("Select a single-resolution 2D image layer.")
            return

        data = layer.data
        if layer.rgb and data.shape[-1] == 4:
            data = data[..., :3]
        self._labels_kwargs = {
            "name": f"{layer.name} CellSAM3",
            "scale": layer.scale,
            "translate": layer.translate,
            "rotate": layer.rotate,
            "shear": layer.shear,
            "affine": layer.affine.affine_matrix.copy(),
        }
        self.button.setEnabled(False)
        self.status.setText("Segmenting…")
        self.worker = create_worker(
            self._segment,
            data,
            self.prompt.currentText(),
            self.diameter.value() or "auto",
            _ignore_errors=True,
        )
        self.worker.returned.connect(self._show_labels)
        self.worker.errored.connect(self._show_error)
        self.worker.finished.connect(self._finish)
        self.worker.start()

    def _segment(self, image, prompt, diameter):
        if self.model is None:
            self.model = cellsam3.load_model()
        return cellsam3.segment(
            self.model, image, text_prompt=prompt, cell_diameter=diameter
        )

    def _show_labels(self, labels):
        self.viewer.add_labels(labels, **self._labels_kwargs)
        self.status.setText("Segmentation complete.")

    def _show_error(self, error):
        self.status.setText(f"{type(error).__name__}: {error}")

    def _finish(self):
        self.worker = None
        self.button.setEnabled(True)
