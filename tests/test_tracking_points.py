"""Click-only tracking end to end: `track_video(points=...)` and the folder runner on synthetic
movies with the stand-in predictor `PointDemo` (container: the window tracker imports torch)."""

import json

import numpy as np
import pytest
import test_tracking_fakes as fk
from test_tracking_fakes import ImageDemo, PointDemo

from cellsam3.video import TrackingConfig, Weights, track_video, write_ctc
from cellsam3.video.run import track

SIZE = 300
D = 10.0  # window side 126: 16 windows on 300 x 300 at the default overlap
T = 12
KW = dict(cell_diameter=D, chunk_when_capped=0, verbose=False)


def movie(discs, n=T, r=5):
    """`discs(t) -> [(cy, cx)]` -> `(n, SIZE, SIZE)` uint16 frames with bright discs of radius `r`."""
    frames = np.full((n, SIZE, SIZE), 100, "uint16")
    for t in range(n):
        for cy, cx in discs(t):
            frames[t][fk.disc(SIZE, cy, cx, r)] = 3000
    return frames


def a(t):
    return 40, 40 + t  # in window 0 only


def b(t):
    return 150, 200 - t  # in windows 6 and 7


def c(t):
    return 250, 60  # never clicked


def seam(t):
    # in windows 0 and 1; leaves window 0 whole by the last frame
    return 40, 100 + 2 * t


THREE = movie(lambda t: [a(t), b(t), c(t)])


def cell_frames(result, cell):
    """The frames on which `cell` has a mask in `result.labels`."""
    labs = result.prompt_labels[cell]
    return [t for t in range(result.n_frames) if np.isin(result.labels[t], labs).any()]


def test_track_video_points_only_clicked_cells():
    demo = PointDemo()
    result = track_video(demo, THREE, points=[[1, 0, *a(0)], [2, 0, *b(0)]], **KW)
    assert result.n_tracks == 2 and set(result.prompt_labels) == {1, 2}
    for cell, at in ((1, a), (2, b)):
        (lab,) = result.prompt_labels[cell]
        assert all(result.labels[t][at(t)] == lab for t in range(T))
    assert (result.labels[:, 250, 60] == 0).all()  # the disc nobody clicked
    assert set(np.unique(result.labels).tolist()) == {0, 1, 2}
    assert demo.clicks and demo.prompts == []  # point prompts only, no text prompt
    assert result.report["prompt"] is None and (result.rows[:, 3] == 0).all()


def test_points_none_is_unchanged():
    frames = np.stack(fk.blob_frames(10))
    kw = dict(text_prompt="nuclear", cell_diameter=12.0, chunk_when_capped=0)
    base = track_video(ImageDemo(), frames, verbose=False, **kw)
    same = track_video(ImageDemo(), frames, points=None, verbose=False, **kw)
    assert (base.labels == same.labels).all() and (base.rows == same.rows).all()
    assert same.prompt_labels == {} and "prompts" not in same.report


def test_cell_in_two_windows_keeps_one_id():
    frames = movie(lambda t: [seam(t)])
    result = track_video(PointDemo(), frames, points=[[5, 0, *seam(0)]], **KW)
    windows = result.report["prompts"]["windows"]
    assert windows == {0: [5], 1: [5]}
    (lab,) = result.prompt_labels[5]
    assert result.n_tracks == 1
    for t in range(T):
        assert set(np.unique(result.labels[t]).tolist()) == {0, lab}
        assert result.labels[t][seam(t)] == lab
    # on the last frame window 0 cuts the disc; the mask comes whole from window 1
    assert (result.labels[-1] == lab).sum() == fk.disc(SIZE, *seam(T - 1), 5).sum()


def test_text_prompt_needed_only_to_estimate_diameter():
    pts = [[1, 0, *a(0)]]
    demo = PointDemo()
    result = track_video(demo, THREE, points=pts, **KW)  # no text_prompt
    assert len(cell_frames(result, 1)) == T and demo.prompts == []
    with pytest.raises(
        ValueError, match=r"text_prompt \('wholecell' or 'nuclear'\) is required"
    ):
        track_video(PointDemo(), THREE, points=pts, verbose=False)


def test_click_past_limit_frames_raises_before_tracking():
    demo = PointDemo()
    frames = movie(lambda t: [a(t)], n=20)
    with pytest.raises(ValueError, match="row 0: frame 12"):
        track_video(demo, frames, points=[[1, 12, *a(12)]], limit_frames=10, **KW)
    assert demo.clicks == [] and demo.n_init == 0


def test_click_past_limit_frames_raises_before_the_diameter_estimate():
    demo = PointDemo()
    frames = movie(lambda t: [a(t)], n=20)
    with pytest.raises(ValueError, match="row 0: frame 12"):
        track_video(
            demo,
            frames,
            points=[[1, 12, *a(12)]],
            text_prompt="nuclear",
            limit_frames=10,
            chunk_when_capped=0,
            verbose=False,
        )
    assert demo.prompts == [] and demo.clicks == [] and demo.n_init == 0


def test_reclick_in_a_new_window_fills_the_gap_backward():
    # the disc leaves the windows of the first click; the click on frame 16 goes to a window
    # with no earlier click of the cell, so its backward sweep from that click fills the gap
    frames = movie(lambda t: [(40, 40 + 8 * t)], n=20)
    pts = [[1, 0, 40, 40], [1, 16, 40, 40 + 8 * 16]]
    result = track_video(PointDemo(), frames, points=pts, **KW)
    assert set(result.report["prompts"]["windows"]) == {0, 1, 2}
    assert len(result.prompt_labels[1]) == 1
    assert cell_frames(result, 1) == list(range(20))


def test_more_cells_in_a_window_than_the_pool_raises_before_tracking():
    demo = PointDemo()
    pts = [[1, 0, 40, 40], [2, 0, 40, 60], [3, 0, 60, 40]]  # all in window 0
    with pytest.raises(ValueError, match=r"window 0 gets 3 .* max_num_objects=2"):
        track_video(demo, THREE, points=pts, max_num_objects=2, **KW)
    assert demo.clicks == [] and demo.n_init == 0


def test_prompt_labels_for_sparse_cell_ids(tmp_path):
    pts = [[70000, 0, *b(0)], [7, 0, *a(0)]]
    result = track_video(PointDemo(), THREE, points=pts, **KW)
    assert set(result.prompt_labels) == {7, 70000}
    assert sorted(lab for v in result.prompt_labels.values() for lab in v) == [1, 2]
    assert int(result.labels.max()) == 2
    out = write_ctc(result, tmp_path / "RES")
    assert len(list(out.glob("mask*.tif"))) == T


BIG = 2**32 + 5  # an int32 array wraps it onto 5


def test_huge_cell_ids_are_not_merged(capsys):
    # cell BIG leaves the movie after frame 7: its loss is reported and printed under its id
    frames = movie(lambda t: [a(t), b(t)] if t < 8 else [a(t)])
    pts = [[5, 0, *a(0)], [BIG, 0, *b(0)]]
    result = track_video(PointDemo(), frames, points=pts, **{**KW, "verbose": True})
    assert set(result.prompt_labels) == {5, BIG}
    (l5,), (lb,) = result.prompt_labels[5], result.prompt_labels[BIG]
    assert l5 != lb and result.n_tracks == 2 and int(result.labels.max()) == 2
    assert cell_frames(result, 5) == list(range(T))
    assert cell_frames(result, BIG) == list(range(8))
    rep = result.report["prompts"]
    assert set(rep["per_cell"]) == {5, BIG}
    assert rep["windows"] == {0: [5], 6: [BIG], 7: [BIG]}
    assert [d["frame"] for d in rep["per_cell"][BIG]["lost"]] == [8, 8]
    assert rep["per_cell"][5]["lost"] == []
    for w, cell in ((0, 5), (6, BIG), (7, BIG)):
        (p,) = rep["passes"][w]  # every first click is on frame 0: no reverse sweep
        assert p["cells"] == [cell]
    assert rep["passes"][6][0]["lost"] == {BIG: 8}
    assert f"lost cell {BIG} at frame 8" in capsys.readouterr().out
    # an error that the routing raises names the user's id
    with pytest.raises(ValueError, match=f"cell {BIG}, frame 0: no window holds all 2"):
        track_video(
            PointDemo(), THREE, points=[[BIG, 0, 10, 10], [BIG, 0, 290, 290]], **KW
        )


def test_report_prompts_fields():
    # cell 1 is first clicked on frame 4 (the reverse sweep fills frames 0-3); cell 2 has
    # clicks on two frames, one of them refined by a negative click off the disc
    pts = [[1, 4, *a(4), 1], [2, 0, *b(0), 1], [2, 6, *b(6), 1], [2, 6, 150, 206, 0]]
    result = track_video(PointDemo(), THREE, points=pts, **KW)
    rep = result.report["prompts"]
    assert set(rep) == {
        "cells",
        "clicks",
        "windows",
        "routing_fallback",
        "per_cell",
        "passes",
    }
    assert rep["cells"] == 2 and rep["clicks"] == 4 and rep["routing_fallback"] == []
    assert rep["windows"] == {0: [1], 6: [2], 7: [2]}
    assert set(rep["passes"]) == set(rep["windows"])
    assert {p["sweep"] for p in rep["passes"][0]} == {"forward", "reverse"}
    assert set(rep["per_cell"]) == {1, 2}
    for cell, v in rep["per_cell"].items():
        assert set(v) == {"first_click", "frames", "lost", "labels"}
        assert v["labels"] == result.prompt_labels[cell]
        assert v["frames"] == len(cell_frames(result, cell)) == T
    assert (
        rep["per_cell"][1]["first_click"] == 4
        and rep["per_cell"][2]["first_click"] == 0
    )
    assert "fit" in result.report and "total" in result.report["seconds"]
    json.dumps(result.report)  # plain types only


def test_lost_cell_is_reported_and_a_long_gap_splits_it():
    # cell 1 is gone on frames 3-8 and clicked again on frame 9: a 6-frame gap, longer than
    # bridge_max_gap, so it is not held open and the cell gets two labels
    frames = movie(lambda t: [a(t)] if t < 3 or t > 8 else [])
    pts = [[1, 0, *a(0)], [1, 9, *a(9)]]
    result = track_video(PointDemo(), frames, points=pts, bridge_max_gap=2, **KW)
    labs = result.prompt_labels[1]
    assert len(labs) == 2 and result.n_tracks == 2
    assert cell_frames(result, 1) == [0, 1, 2, 9, 10, 11]
    v = result.report["prompts"]["per_cell"][1]
    assert v["frames"] == 6
    assert {"window": 0, "sweep": "forward", "frame": 3} in v["lost"]
    # with the default bridge_max_gap (8) the gap is held open: one label
    held = track_video(PointDemo(), frames, points=pts, **KW)
    assert len(held.prompt_labels[1]) == 1 and len(cell_frames(held, 1)) == T


def test_two_cells_are_never_joined():
    # cell 1 ends on frame 4; cell 2 starts next to it on frame 6, close enough that the text
    # path would bridge the two fragments into one track
    frames = movie(lambda t: [(40, 40)] if t < 5 else ([(40, 43)] if t > 5 else []))
    pts = [[1, 0, 40, 40], [2, 6, 40, 43]]
    result = track_video(PointDemo(), frames, points=pts, **KW)
    (l1,), (l2,) = result.prompt_labels[1], result.prompt_labels[2]
    assert l1 != l2 and result.n_tracks == 2
    assert cell_frames(result, 1) == [0, 1, 2, 3, 4]
    assert cell_frames(result, 2) == list(range(6, T))


def test_clicked_cell_with_no_mask_is_reported(capsys):
    pts = [[1, 0, *a(0)], [3, 0, 200, 200]]  # cell 3: a click on the background
    result = track_video(PointDemo(), THREE, points=pts, **KW)
    assert result.prompt_labels[3] == [] and result.prompt_labels[1]
    assert result.report["prompts"]["per_cell"][3]["frames"] == 0
    assert (
        "warning: clicked cell(s) 3 have no mask on any frame"
        in capsys.readouterr().out
    )


def test_small_clicked_cell_is_kept():
    # 29 px, below the default min_area and min_area_canvas (40), which the text path applies
    frames = movie(lambda t: [a(t)], r=3)
    result = track_video(PointDemo(), frames, points=[[1, 0, *a(0)]], **KW)
    assert TrackingConfig().min_area == 40 == TrackingConfig().min_area_canvas
    assert len(cell_frames(result, 1)) == T
    assert (result.labels[0] > 0).sum() == fk.disc(SIZE, *a(0), 3).sum() < 40


class OOMPointDemo(PointDemo):
    """`PointDemo` whose first `n_oom` propagations run out of GPU memory."""

    def __init__(self, n_oom):
        super().__init__()
        self.n_oom = n_oom

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        if self.n_oom:
            self.n_oom -= 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return super().propagate_in_video(
            state, start_frame_idx, max_frame_num_to_track
        )


def test_click_window_oom_is_retried_with_shorter_passes():
    result = track_video(OOMPointDemo(1), THREE, points=[[1, 0, *a(0)]], **KW)
    assert result.report["fit"]["oom_retries"] == [{"window": 0, "frames_per_pass": 8}]
    # carried across the seam of the 8-frame chunks
    assert len(cell_frames(result, 1)) == T


def test_prompt_labels_follow_the_lineage_relabel(monkeypatch):
    def divide(labels, raw_frames, ckpt, cfg, verbose=True):
        # a division on frame 6: the mother (label 1) continues as the new label 3
        tail = labels[6:]
        tail[tail == 1] = 3
        rows = np.array([[1, 0, 5, 0], [2, 0, T - 1, 0], [3, 6, T - 1, 1]], np.int64)
        return labels, rows, {"events": 1}

    monkeypatch.setattr("cellsam3.video.lineage.add_parent_links", divide)
    pts = [[1, 0, *a(0)], [2, 0, *b(0)]]
    result = track_video(PointDemo(), THREE, points=pts, lineage="unused.pt", **KW)
    assert result.prompt_labels == {1: [1, 3], 2: [2]}
    assert result.report["prompts"]["per_cell"][1]["labels"] == [1, 3]
    assert result.report["prompts"]["per_cell"][1]["frames"] == T


def test_folder_runner_takes_points_without_a_prompt(tmp_path):
    # "mydata" implies no prompt; with clicks and a diameter none is needed
    seq = tmp_path / "mydata" / "01"
    fk.write_sequence(seq, list(THREE))
    cfg = TrackingConfig(diameter=D, chunk_when_capped=0)
    rep = track(
        seq,
        tmp_path / "RES",
        Weights(),
        cfg,
        demo=PointDemo(),
        verbose=False,
        points=[[1, 0, *a(0)]],
    )
    assert rep["prompts"]["per_cell"][1]["frames"] == T
    assert len(list((tmp_path / "RES").glob("mask*.tif"))) == T
    with pytest.raises(ValueError, match="row 0: frame 12"):
        track(
            seq,
            tmp_path / "o",
            Weights(),
            cfg,
            demo=PointDemo(),
            points=[[1, 12, 5, 5]],
        )
