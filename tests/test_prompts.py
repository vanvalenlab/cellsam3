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


def assert_in_windows(r, plan):
    for cells in r.per_window.values():
        for rows in cells.values():
            for _, wy, wx, _ in rows:
                assert 0 <= wy < plan.side and 0 <= wx < plan.side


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
    with pytest.raises(ValueError, match="cell 4, frame 0 has no positive click"):
        validate_points(rows, 10, SHAPE)


def test_validate_negative_only_frame_raises():
    # a positive click on another frame does not seed this one
    rows = [[1, 0, 5, 6, 1], [1, 3, 9, 9, 0], [1, 3, 9, 12, 0]]
    msg = (
        r"cell 1, frame 3 has no positive click \(label 1\); a negative click refines a "
        r"positive one on the same frame"
    )
    with pytest.raises(ValueError, match=msg):
        validate_points(rows, 10, SHAPE)
    # a negative click next to a positive one on the same frame is a refinement
    ok = validate_points(
        [[1, 0, 5, 6, 1], [1, 3, 9, 9, 1], [1, 3, 9, 12, 0]], 10, SHAPE
    )
    assert ok[:, 4].tolist() == [1, 1, 0]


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
    assert_in_windows(r, plan)


def test_route_click_near_a_seam_skips_that_window(plan):
    # x=225 is 5 px inside window 6 (left seam) but 69 px from window 5's right seam
    r = route(validate_points([[1, 0, 367, 225]], 5, SHAPE), plan, D)
    assert sorted(r.per_window) == [5]
    assert r.fallback == []


def test_route_frame_border_is_not_a_seam(plan):
    r = route(validate_points([[1, 0, 100, 2]], 5, SHAPE), plan, D)
    assert sorted(r.per_window) == [0]
    assert r.fallback == []


def test_route_far_apart_clicks_raise(plan):
    pts = validate_points([[1, 0, 350, 50], [1, 0, 350, 850]], 5, SHAPE)
    with pytest.raises(ValueError, match="no window holds all") as e:
        route(pts, plan, D)
    assert "cell 1, frame 0" in str(e.value) and "800 px" in str(e.value)


def test_route_clicks_near_a_seam_use_fallback(plan):
    # window 0 holds both but its right seam is 4 px from x=290; window 1 holds both but its
    # left seam is 5 px from x=225; half a cell is 11.65 px, so neither is eligible
    pts = validate_points([[1, 0, 100, 225], [1, 0, 100, 290]], 5, SHAPE)
    r = route(pts, plan, D)
    assert list(r.per_window) == [1]
    assert len(r.fallback) == 1
    fb = r.fallback[0]
    assert (fb["cell"], fb["frame"], fb["window"]) == (1, 0, 1)
    assert fb["seam_distance"] == 5.0
    assert_in_windows(r, plan)


def test_route_click_exactly_half_a_cell_from_a_seam_is_eligible():
    plan24 = plan_windows(*SHAPE, 24.0)
    w = plan24.windows[0]
    pts = validate_points([[1, 0, 100, w.x + w.side - 12]], 5, SHAPE)
    r = route(pts, plan24, 24.0)
    assert 0 in r.per_window and r.fallback == []
    assert_in_windows(r, plan24)


def test_route_single_padded_window_takes_every_click():
    small = (100, 120)
    p1 = plan_windows(*small, D)
    assert len(p1.windows) == 1
    pts = validate_points([[1, 0, 5, 3], [1, 0, 90, 110], [2, 1, 50, 60]], 3, small)
    r = route(pts, p1, D)
    assert list(r.per_window) == [0] and r.fallback == []
    assert sum(len(v) for v in r.per_window[0].values()) == 3
    assert_in_windows(r, p1)


def test_route_cell_with_clicks_on_two_frames_in_two_windows(plan):
    pts = validate_points([[1, 40, 367, 600], [1, 0, 367, 300]], 50, SHAPE)
    r = route(pts, plan, D)
    assert sorted(r.per_window) == [6, 7]
    assert [row[0] for row in r.per_window[6][1]] == [0]
    assert [row[0] for row in r.per_window[7][1]] == [40]
    assert r.fallback == []
    assert_in_windows(r, plan)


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


def test_read_points_accepts_a_utf8_bom(tmp_path):
    f = tmp_path / "p.csv"
    f.write_bytes(b"\xef\xbb\xbfcell,frame,y,x\r\n1,0,5,6\r\n")
    assert read_points(f).tolist() == [[1, 0, 5, 6, 1]]


def test_read_points_duplicate_column_raises(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("cell,frame,y,x,y\n1,0,5,6,7\n")
    with pytest.raises(ValueError, match="duplicate column 'y'"):
        read_points(f)


def test_read_points_row_with_a_wrong_field_count_raises(tmp_path):
    # a short row must not get label 1, and an extra field must not be dropped
    f = tmp_path / "p.csv"
    f.write_text("cell,frame,y,x,label\n1,0,5,6,1\n2,0,7,8\n")
    with pytest.raises(ValueError, match="p.csv, line 3: 4 fields, the header has 5"):
        read_points(f)
    g = tmp_path / "q.csv"
    g.write_text("cell,frame,y,x\n1,0,5,6,0\n")
    with pytest.raises(ValueError, match="q.csv, line 2: 5 fields, the header has 4"):
        read_points(g)
