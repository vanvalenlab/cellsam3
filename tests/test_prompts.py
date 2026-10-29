"""Click validation, routing to windows, and the CSV reader (pure numpy)."""

import numpy as np
import pytest

import cellsam3
from cellsam3.io import read_points
from cellsam3.video.prompts import route, seam_distance, validate_points
from cellsam3.video.window import plan_windows

D = 23.3
SHAPE = (700, 1100)


@pytest.fixture(scope="module")
def plan():
    return plan_windows(*SHAPE, D)


def test_validate_accepts_four_columns_and_adds_label_one():
    out = validate_points([[1, 0, 5, 6], [2, 3, 7, 8]], 10, SHAPE)
    assert out.shape == (2, 5)
    assert out.dtype == np.float64
    assert out[:, 4].tolist() == [1, 1]


@pytest.mark.parametrize(
    "rows, phrase",
    [
        ([[1, 0, 5, 6, 1], [0, 0, 5, 6, 1]], "cell id 0 must be an integer >= 1"),
        ([[1, 0, 5, 6, 1], [1.5, 0, 5, 6, 1]], "cell id 1.5 must be an integer >= 1"),
        ([[1, 0, 5, 6, 1], [1, 10, 5, 6, 1]], "frame 10 must be an integer in 0..9"),
        ([[1, 0, 5, 6, 1], [1, -1, 5, 6, 1]], "frame -1 must be an integer in 0..9"),
        ([[1, 0, 5, 6, 1], [1, np.nan, 5, 6, 1]], "frame nan must be an integer"),
        (
            [[1, 0, 5, 6, 1], [1, 0, 700, 6, 1]],
            r"\(y, x\) = \(700, 6\) is outside the 700x1100 frame",
        ),
        (
            [[1, 0, 5, 6, 1], [1, 0, 5, np.nan, 1]],
            "is outside the 700x1100 frame",
        ),
        ([[1, 0, 5, 6, 1], [1, 0, 5, 6, 2]], "label 2 must be 0 or 1"),
    ],
)
def test_validate_errors_name_the_row(rows, phrase):
    with pytest.raises(ValueError, match=r"row 1:.*" + phrase):
        validate_points(rows, 10, SHAPE)


def test_validate_empty_and_bad_shape():
    with pytest.raises(ValueError, match="points is empty"):
        validate_points(np.empty((0, 5)), 10, SHAPE)
    with pytest.raises(
        ValueError, match=r"must have 4 or 5 columns .* got shape \(2, 3\)"
    ):
        validate_points([[1, 0, 5], [1, 0, 6]], 10, SHAPE)


def test_validate_float_integer_frame_ok_fraction_rejected():
    assert validate_points([[1, 3.0, 5, 6]], 10, SHAPE)[0, 1] == 3
    with pytest.raises(ValueError, match="row 0: frame 1.5"):
        validate_points([[1, 1.5, 5, 6]], 10, SHAPE)


def test_validate_negative_only_cell_raises():
    rows = [[1, 0, 5, 6, 1], [4, 0, 9, 9, 0]]
    with pytest.raises(ValueError, match="cell 4 has no positive click"):
        validate_points(rows, 10, SHAPE)


def test_seam_distance_conventions(plan):
    H, W = SHAPE
    inner = plan.windows[6]  # interior: all four edges are seams
    c = inner.side // 2
    assert seam_distance(inner.y + c, inner.x + c, inner, H, W) == c
    assert seam_distance(inner.y - 1, inner.x + c, inner, H, W) == float("-inf")
    assert seam_distance(inner.y + c, inner.x + inner.side, inner, H, W) == float(
        "-inf"
    )
    tl = plan.windows[0]
    assert seam_distance(3, 4, tl, H, W) == tl.side - 4  # top, left on the border
    assert seam_distance(3, 4, tl, H, W) > 0
    assert seam_distance(0, 0, tl, H, W) == tl.side  # bottom and right are seams
    assert seam_distance(tl.side - 1, tl.side - 1, tl, H, W) == 1


def test_route_single_click_goes_to_every_window_that_holds_it(plan):
    r = route(validate_points([[1, 0, 367, 477]], 5, SHAPE), plan, D)
    assert sorted(r.per_window) == [6, 7]
    assert r.fallback == []
    for i in (6, 7):
        w = plan.windows[i]
        assert r.per_window[i] == {1: [(0, 367 - w.y, 477 - w.x, 1)]}


def test_route_click_near_a_seam_skips_that_window(plan):
    # x=225 is 5 px inside window 6 (left seam) but 69 px from window 5's right seam
    r = route(validate_points([[1, 0, 367, 225]], 5, SHAPE), plan, D)
    assert sorted(r.per_window) == [5]
    assert r.fallback == []


def test_route_frame_border_is_not_a_seam(plan):
    r = route(validate_points([[1, 0, 100, 2]], 5, SHAPE), plan, D)
    assert sorted(r.per_window) == [0]
    assert r.fallback == []


def test_route_far_apart_clicks_use_fallback(plan):
    pts = validate_points([[1, 0, 350, 50], [1, 0, 350, 850]], 5, SHAPE)
    r = route(pts, plan, D)
    assert len(r.per_window) == 1
    assert len(r.fallback) == 1
    fb = r.fallback[0]
    assert (fb["cell"], fb["frame"]) == (1, 0)
    assert list(r.per_window) == [fb["window"]]
    assert fb["seam_distance"] == float("-inf")  # no window holds both clicks


def test_route_cell_with_clicks_on_two_frames_in_two_windows(plan):
    pts = validate_points([[1, 40, 367, 600], [1, 0, 367, 300]], 50, SHAPE)
    r = route(pts, plan, D)
    assert sorted(r.per_window) == [6, 7]
    assert [row[0] for row in r.per_window[6][1]] == [0]
    assert [row[0] for row in r.per_window[7][1]] == [40]
    assert r.fallback == []


def test_route_sorts_by_frame_and_keeps_input_order_on_one_frame(plan):
    pts = validate_points(
        [[1, 5, 367, 300, 1], [1, 2, 367, 310, 0], [1, 2, 367, 305, 1]], 10, SHAPE
    )
    rows = route(pts, plan, D).per_window[6][1]
    assert [(t, wx, lab) for t, _, wx, lab in rows] == [
        (2, 90, 0),
        (2, 85, 1),
        (5, 80, 1),
    ]


def test_read_points_columns_by_name_and_default_label(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("x,y,frame,cell\n6,5,0,1\n8,7,3,2\n")
    out = read_points(f)
    assert out.shape == (2, 5) and out.dtype == np.float64
    assert out.tolist() == [[1, 0, 5, 6, 1], [2, 3, 7, 8, 1]]
    g = tmp_path / "q.csv"
    g.write_text("cell,frame,y,x,label\n1,0,5,6,0\n")
    assert read_points(g)[0, 4] == 0
    assert cellsam3.read_points is read_points


def test_read_points_unknown_column_raises(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("cell,frame,y,x,color\n1,0,5,6,red\n")
    with pytest.raises(ValueError, match="color"):
        read_points(f)
    g = tmp_path / "q.csv"
    g.write_text("cell,frame,y\n1,0,5\n")
    with pytest.raises(ValueError, match="missing column 'x'"):
        read_points(g)
