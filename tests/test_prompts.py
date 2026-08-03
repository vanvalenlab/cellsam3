"""Coordinate handling for click/box prompts.

The conversions here are the kind that fail silently: napari stores (row, col) and SAM wants
(x, y), so getting it backwards segments the mirror-image location rather than raising. On a
dense field of cells that reads as the model being wrong.
"""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("napari", reason="needs the [napari] extra")

from cellsam3.napari_plugin._widget import _boxes_in_frame, _points_in_frame  # noqa: E402


class FakeLayer:
    """Stands in for a napari Points/Shapes layer: just `.data` and a length."""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)


# --- points --------------------------------------------------------------------------
def test_points_are_swapped_to_xy():
    layer = FakeLayer(np.array([[10.0, 200.0], [30.0, 40.0]]))   # (row, col) = (y, x)
    out = _points_in_frame(layer, t=0)
    assert out.tolist() == [[200.0, 10.0], [40.0, 30.0]]         # (x, y)


def test_points_none_when_absent_or_empty():
    assert _points_in_frame(None, t=0) is None
    assert _points_in_frame(FakeLayer(np.zeros((0, 2))), t=0) is None


def test_points_on_a_stack_are_filtered_to_the_current_frame():
    layer = FakeLayer(np.array([
        [0.0, 10.0, 200.0],      # t=0
        [1.0, 30.0, 40.0],       # t=1
        [1.0, 50.0, 60.0],       # t=1
    ]))
    assert _points_in_frame(layer, t=0).tolist() == [[200.0, 10.0]]
    assert _points_in_frame(layer, t=1).tolist() == [[40.0, 30.0], [60.0, 50.0]]
    assert _points_in_frame(layer, t=2) is None


# --- boxes ---------------------------------------------------------------------------
def test_rectangle_becomes_xyxy():
    rect = np.array([[10.0, 20.0], [10.0, 60.0], [50.0, 60.0], [50.0, 20.0]])  # (y, x)
    out = _boxes_in_frame(FakeLayer([rect]), t=0)
    assert out.tolist() == [[20.0, 10.0, 60.0, 50.0]]            # x0, y0, x1, y1


def test_any_shape_reduces_to_its_bounding_box():
    """A polygon or ellipse should work as a box prompt, not be silently dropped."""
    poly = np.array([[10.0, 30.0], [25.0, 80.0], [70.0, 55.0], [40.0, 15.0], [15.0, 22.0]])
    out = _boxes_in_frame(FakeLayer([poly]), t=0)
    assert out.tolist() == [[15.0, 10.0, 80.0, 70.0]]


def test_boxes_none_when_absent_or_empty():
    assert _boxes_in_frame(None, t=0) is None
    assert _boxes_in_frame(FakeLayer([]), t=0) is None


def test_boxes_on_a_stack_are_filtered_to_the_current_frame():
    r0 = np.array([[0.0, 10.0, 20.0], [0.0, 10.0, 60.0], [0.0, 50.0, 60.0], [0.0, 50.0, 20.0]])
    r1 = np.array([[1.0, 11.0, 21.0], [1.0, 11.0, 61.0], [1.0, 51.0, 61.0], [1.0, 51.0, 21.0]])
    assert _boxes_in_frame(FakeLayer([r0, r1]), t=0).tolist() == [[20.0, 10.0, 60.0, 50.0]]
    assert _boxes_in_frame(FakeLayer([r0, r1]), t=1).tolist() == [[21.0, 11.0, 61.0, 51.0]]


# --- point grouping ------------------------------------------------------------------
def test_default_is_one_object_per_point():
    """SAM's own convention is that a point SET describes one mask. Ours is one cell per
    click, because that is what clicking twenty cells in napari is meant to produce."""
    from cellsam3.model import _iter_point_groups

    groups = list(_iter_point_groups([[1, 1], [2, 2], [3, 3]], None, None))
    assert len(groups) == 3
    assert all(len(coords) == 1 for coords, _ in groups)


def test_explicit_groups_merge_points_into_one_object():
    from cellsam3.model import _iter_point_groups

    groups = list(_iter_point_groups([[1, 1], [2, 2], [9, 9]], [1, 0, 1], [0, 0, 1]))
    assert len(groups) == 2
    (first_coords, first_labels), (second_coords, _) = groups
    assert len(first_coords) == 2 and first_labels.tolist() == [1, 0]
    assert len(second_coords) == 1


def test_group_with_only_negative_clicks_is_dropped():
    """A group of pure negatives describes no object; prompting with it would ask SAM to
    segment 'not here' and get back an arbitrary mask."""
    from cellsam3.model import _iter_point_groups

    assert list(_iter_point_groups([[1, 1], [2, 2]], [0, 0], [0, 0])) == []
