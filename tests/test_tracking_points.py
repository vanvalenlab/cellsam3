"""Click tracking end to end: `track_video(points=...)`, with and without `detect=True`, the
folder runner and the CLI on synthetic movies with the stand-in predictor `PointDemo`
(container: the window tracker imports torch)."""

import json

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from scipy import ndimage
from test_tracking_fakes import ImageDemo, PointDemo

from cellsam3.video import TrackingConfig, Weights, run, track_video, write_ctc
from cellsam3.video.merge import NOT_ADOPTED_NO_FRAMES, NOT_ADOPTED_NO_MATCH
from cellsam3.video.run import track
from cellsam3.video.sequence import run_sequence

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


def test_point_runs_skip_the_object_and_lineage_stages(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the object stages must not run on a click-point run")

    monkeypatch.setattr("cellsam3.video.pipeline.objects_and_lineage", boom)
    pts = [[1, 0, *a(0)], [2, 0, *b(0)]]
    result = track_video(PointDemo(), THREE, points=pts, lineage="unused.pt", **KW)
    assert result.report["objects"] == {"mode": "skipped", "why": "click-point run"}
    assert result.prompt_labels == {1: [1], 2: [2]}
    assert (result.rows[:, 3] == 0).all()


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


# ------------------------------------------------------------- text plus clicks --------------
SQ = (40, 230)  # the centre of a 9 x 9 square cell, in windows 2 and 3


class MissDemo(PointDemo):
    """`PointDemo` whose text prompt misses every square cell (a bright component that fills
    its bounding box, also when a window cuts it). A click still finds a square: the click
    path reads the clicked component."""

    def _scene(self, f):
        out = []
        for k, m in super()._scene(f):
            ys, xs = np.nonzero(m)
            if m.sum() < 0.95 * (np.ptp(ys) + 1) * (np.ptp(xs) + 1):
                out.append((k, m))
        return out


def detect_movie(*discs):
    """Discs at `discs(t)` (as `movie`) plus the static square cell at `SQ`."""
    frames = movie(lambda t: [d(t) for d in discs])
    frames[:, SQ[0] - 4 : SQ[0] + 5, SQ[1] - 4 : SQ[1] + 5] = 3000
    return frames


def square_mask():
    m = np.zeros((SIZE, SIZE), bool)
    m[SQ[0] - 4 : SQ[0] + 5, SQ[1] - 4 : SQ[1] + 5] = True
    return m


def track_masks(result):
    """Each track's mask over all frames, as bytes: the tracks compared without their labels."""
    return {(result.labels == lab).tobytes() for lab in result.rows[:, 0].tolist()}


DKW = dict(text_prompt="nuclear", **KW)


def test_detect_adds_missed_and_keeps_others():
    frames = detect_movie(a, b, c)
    text = track_video(MissDemo(), frames, **DKW)
    assert not text.labels[:, SQ[0], SQ[1]].any()  # the detector misses the square
    result = track_video(MissDemo(), frames, points=[[9, 0, *SQ]], detect=True, **DKW)
    (lab,) = result.prompt_labels[9]
    assert all(((result.labels[t] == lab) == square_mask()).all() for t in range(T))
    # every text track is in the result with the same masks; the square is the one more
    whole = np.broadcast_to(square_mask(), result.labels.shape)
    assert track_masks(result) == track_masks(text) | {whole.tobytes()}
    assert result.n_tracks == text.n_tracks + 1
    assert result.report["prompt"] == "nuclear"
    merge = result.report["prompts"]["merge"]
    assert merge["cells_added"] == [9] and merge["auto_dropped"] == 0
    assert merge["clipped"] == 0 and merge["conflict_px"] == 0
    cell = result.report["prompts"]["per_cell"][9]
    assert cell["adopted_text_track"] is None
    assert cell["why_not_adopted"] == NOT_ADOPTED_NO_MATCH
    assert cell["clipped"] == 0
    # the text path's report fields stay
    for key in (
        "stitch",
        "windows_empty",
        "capped_windows",
        "objects_per_frame_median",
    ):
        assert key in result.report
    assert result.report["stitch"] == text.report["stitch"]
    # the text path's assembly is that of the text-only run; the final one bridges nothing
    assert result.report["prompts"]["text_write"] == text.report["write"]
    assert result.report["write"]["bridged"] == 0


def test_detect_replaces_a_found_cell_with_the_click():
    frames = detect_movie(a, b, c)
    text = track_video(MissDemo(), frames, **DKW)
    result = track_video(MissDemo(), frames, points=[[4, 0, *a(0)]], detect=True, **DKW)
    (lab,) = result.prompt_labels[4]
    for t in range(T):
        on_a = fk.disc(SIZE, *a(t), 5)
        assert ((result.labels[t] == lab) == on_a).all()  # one label, no second mask
    assert result.n_tracks == text.n_tracks
    merge = result.report["prompts"]["merge"]
    assert merge["auto_dropped"] == T and merge["cells_added"] == []
    assert merge["auto_split"] == 0 and merge["handed_over"] == []
    # the click track has the text track's pixels here, so every track is the text run's
    assert track_masks(result) == track_masks(text)
    # clicked on frame 0, the cell has no text frames before its first match to adopt
    cell = result.report["prompts"]["per_cell"][4]
    assert cell["adopted_text_track"] is None
    assert cell["why_not_adopted"] == NOT_ADOPTED_NO_FRAMES


def test_detect_late_click_on_a_found_cell_adopts_its_text_track():
    # the text label follows disc a from frame 0 and the click is on frame 5: the cell
    # keeps the text label's frames 0-4 under its id, one label over the whole movie (before
    # adoption: two unlinked labels, and `prompt_labels` named only the second)
    frames = detect_movie(a, b, c)
    text = track_video(MissDemo(), frames, **DKW)
    pts = [[4, 5, *a(5)]]
    result = track_video(MissDemo(), frames, points=pts, detect=True, **DKW)
    (lab,) = result.prompt_labels[4]
    for t in range(T):
        assert ((result.labels[t] == lab) == fk.disc(SIZE, *a(t), 5)).all()
    assert cell_frames(result, 4) == list(range(T))
    assert result.n_tracks == text.n_tracks and track_masks(result) == track_masks(text)
    cell = result.report["prompts"]["per_cell"][4]
    assert cell["adopted_text_track"] == [0, 4] and cell["frames"] == T
    assert cell["why_not_adopted"] is None
    merge = result.report["prompts"]["merge"]
    assert merge["auto_dropped"] == T - 5 and merge["cells_added"] == []
    assert set(merge) == {
        "auto_dropped",
        "auto_split",
        "clipped",
        "hand_overs",
        "handed_over",
        "cells_added",
        "conflict_px",
    }


def j(t):
    # jumps on frame 6: the click track loses it (no overlap), the text track keeps it
    return (150, 200) if t < 6 else (150, 215)


def test_detect_report_merge_uses_user_ids():
    frames = detect_movie(a, j)
    pts = [[7, 0, *SQ], [70000, 0, *j(0)]]
    result = track_video(MissDemo(), frames, points=pts, detect=True, **DKW)
    merge = result.report["prompts"]["merge"]
    assert merge["cells_added"] == [7]  # the square: no text track to match
    # the cells that a text track continued, in user ids, and the count of hand-overs
    assert merge["handed_over"] == [70000] and merge["hand_overs"] == 1
    assert "offset" not in merge
    assert set(result.prompt_labels) == {7, 70000}
    assert set(result.report["prompts"]["per_cell"]) == {7, 70000}
    # the text track carries cell 70000 after its click track is lost: one label
    assert len(result.prompt_labels[70000]) == 1
    assert cell_frames(result, 70000) == list(range(T))
    lost = result.report["prompts"]["per_cell"][70000]["lost"]
    assert {d["frame"] for d in lost} == {6}
    json.dumps(result.report)  # plain types only


def test_detect_long_gap_in_a_clicked_cell_splits_it():
    # the square (no text track, so no hand-over) is gone on frames 3-8 and clicked again on
    # frame 9: a 6-frame gap, longer than bridge_max_gap, so it is not held open
    frames = detect_movie(a, c)
    frames[3:9][:, square_mask()] = 100
    pts = [[9, 0, *SQ], [9, 9, *SQ]]
    kw = dict(points=pts, detect=True, **DKW)
    result = track_video(MissDemo(), frames, bridge_max_gap=2, **kw)
    assert len(result.prompt_labels[9]) == 2
    assert cell_frames(result, 9) == [0, 1, 2, 9, 10, 11]
    assert not result.labels[3:9][:, square_mask()].any()  # empty on the gap
    assert result.report["prompts"]["merge"]["cells_added"] == [9]
    # with the default bridge_max_gap (8) the gap is held open: one label, as in click-only
    held = track_video(MissDemo(), frames, **kw)
    assert len(held.prompt_labels[9]) == 1 and len(cell_frames(held, 9)) == T


def test_detect_never_bridges_a_clicked_cell():
    # the square (a missed cell) is gone from frame 5; from frame 8 (an init candidate of the
    # empty text windows) a disc that the detector finds is next to where it was, close
    # enough that the text path would bridge the two
    frames = detect_movie(a, c)
    frames[5:][:, square_mask()] = 100
    near = (SQ[0], SQ[1] + 2)
    for t in range(8, T):
        frames[t][fk.disc(SIZE, *near, 5)] = 3000
    result = track_video(MissDemo(), frames, points=[[9, 0, *SQ]], detect=True, **DKW)
    (lab,) = result.prompt_labels[9]
    assert cell_frames(result, 9) == [0, 1, 2, 3, 4]
    disc_lab = int(result.labels[8][near])
    assert disc_lab not in (0, lab)
    assert all(result.labels[t][near] == disc_lab for t in range(8, T))
    assert not result.labels[5:8][:, square_mask()].any()  # no fill across the gap


def k(t):
    return 60, 15  # in window 0 only, left of `a`


def test_detect_never_joins_a_split_text_track_back():
    # cell 3 is clicked on disc k (frame 0), on disc a (frame 4) and on k again (frame 7). The
    # text track of a is kept on frames 0-3, replaced by the cell on 4-6, and kept again from
    # frame 7 under a new id, near and soon enough to bridge. a moves, so a join would hold a
    # piece of its frame-3 mask beside the clicked mask on frames 4-6
    frames = movie(lambda t: [a(t), k(t)])
    pts = [[3, 0, *k(0)], [3, 4, *a(4)], [3, 7, *k(7)]]
    result = track_video(MissDemo(), frames, points=pts, detect=True, **DKW)
    merge = result.report["prompts"]["merge"]
    assert merge["auto_split"] == 2 and merge["auto_dropped"] == T  # a from 7, k on 4-6
    (lab,) = result.prompt_labels[3]
    on_a = [int(result.labels[t][a(t)]) for t in range(T)]
    assert on_a[4:7] == [lab] * 3
    assert on_a[:4] == [on_a[0]] * 4 and on_a[7:] == [on_a[7]] * 5
    assert on_a[0] != on_a[7] and not {on_a[0], on_a[7]} & {0, lab}  # two labels
    k_lab = int(result.labels[4][k(4)])
    for t in range(4, 7):
        assert set(np.unique(result.labels[t]).tolist()) == {0, lab, k_lab}
    assert result.n_tracks == 4


def test_detect_tracks_a_clicked_daughter_forward_only():
    # the mother disc divides on frame 6 into a disc that the detector finds and the square,
    # which it misses. The square overlaps the mother, so a backward sweep from its click
    # follows it into the mother, and the merge would give the mother the cell's id
    mother, sister = (SQ[0], SQ[1] - 2), (SQ[0], SQ[1] - 16)
    frames = movie(lambda t: [a(t), mother if t < 6 else sister])
    frames[6:][:, square_mask()] = 3000
    pts = [[9, 6, *SQ]]
    text = track_video(MissDemo(), frames, **DKW)
    result = track_video(MissDemo(), frames, points=pts, detect=True, **DKW)
    (lab,) = result.prompt_labels[9]
    assert cell_frames(result, 9) == list(range(6, T))
    on_mother = [int(result.labels[t][mother]) for t in range(6)]
    assert on_mother == [on_mother[0]] * 6 and on_mother[0] not in (0, lab)
    # the text tracks are those of the text run; the cell is the square from frame 6
    cell = np.zeros(result.labels.shape, bool)
    cell[6:] = square_mask()
    assert track_masks(result) == track_masks(text) | {cell.tobytes()}
    prompts = result.report["prompts"]
    assert prompts["sweeps"] == "forward"
    assert {p["sweep"] for ps in prompts["passes"].values() for p in ps} == {"forward"}
    assert prompts["merge"]["auto_dropped"] == 0
    # the cell matched no text track, so it adopted none
    assert prompts["per_cell"][9]["adopted_text_track"] is None
    assert prompts["per_cell"][9]["why_not_adopted"] == NOT_ADOPTED_NO_MATCH
    # click-only mode still sweeps backward, into the mother
    only = track_video(MissDemo(), frames, points=pts, **KW)
    (only_lab,) = only.prompt_labels[9]
    assert cell_frames(only, 9) == list(range(T))
    for t in range(6):
        assert ((only.labels[t] == only_lab) == fk.disc(SIZE, *mother, 5)).all()
    assert "sweeps" not in only.report["prompts"]
    assert "adopted_text_track" not in only.report["prompts"]["per_cell"][9]
    assert "why_not_adopted" not in only.report["prompts"]["per_cell"][9]
    assert "text_write" not in only.report["prompts"]


def nb(t):
    # a neighbour of `a`, 12 px to its right (window 0 only)
    return 40, 52 + t


@pytest.mark.parametrize("neighbour", [False, True])
def test_detect_adopts_a_text_history_that_the_text_path_bridged(neighbour):
    # scenario A: disc a is gone on frames 4-6, so its text window restarts and has two ids for
    # it; the text path bridges them into one text label. The cell is clicked on frame 8 and
    # keeps the whole text label (merged onto the text canvases, it would adopt only frame 7
    # of the second id). A2 (`neighbour`): a neighbour starts on frame 7, 16 px from a's last
    # position before the gap: a bridge candidate too, but the text path bridges a. The text
    # track that starts near the clicked cell keeps its own label, and every text
    # track keeps its masks
    def discs(t):
        out = [b(t), c(t)] + ([] if t in (4, 5, 6) else [a(t)])
        return out + ([nb(t)] if neighbour and t >= 7 else [])

    frames = movie(discs)
    text = track_video(MissDemo(), frames, **DKW)
    text_a = int(text.labels[0][a(0)])
    assert text.tracks[text_a] == (0, T - 1) and text.report["write"]["bridged"] == 1
    result = track_video(MissDemo(), frames, points=[[4, 8, *a(8)]], detect=True, **DKW)
    (lab,) = result.prompt_labels[4]
    assert ((result.labels == lab) == (text.labels == text_a)).all()
    assert cell_frames(result, 4) == list(range(T))
    assert track_masks(result) == track_masks(text)
    cell = result.report["prompts"]["per_cell"][4]
    assert cell["adopted_text_track"] == [0, 7] and cell["why_not_adopted"] is None
    assert result.report["prompts"]["text_write"] == text.report["write"]
    assert result.report["write"]["bridged"] == 0
    if neighbour:
        n_lab = int(result.labels[7][nb(7)])
        assert n_lab not in (0, lab)
        assert all(result.labels[t][nb(t)] == n_lab for t in range(7, T))
        assert not (result.labels[:7] == n_lab).any()


def test_detect_click_on_a_text_dropout_adopts_the_text_label():
    # on frame 5 disc a is a square, which the detector misses: the text window restarts,
    # and the text path bridges the two ids and fills frame 5 with the frame-4 mask. The cell is
    # clicked on frame 5, its first missed frame: it takes the text label there (IoU 0.78) and
    # keeps frames 0-4
    frames = THREE.copy()
    y, x = a(5)
    frames[5][fk.disc(SIZE, y, x, 5)] = 100
    frames[5][y - 4 : y + 5, x - 4 : x + 5] = 3000
    text = track_video(MissDemo(), frames, **DKW)
    text_a = int(text.labels[0][a(0)])
    assert text.tracks[text_a] == (0, T - 1) and text.report["write"]["bridged"] == 1
    result = track_video(MissDemo(), frames, points=[[4, 5, y, x]], detect=True, **DKW)
    (lab,) = result.prompt_labels[4]
    assert cell_frames(result, 4) == list(range(T))
    for t in range(T):
        want = text.labels[t] == text_a
        if t == 5:
            want = np.zeros_like(want)
            want[y - 4 : y + 5, x - 4 : x + 5] = True  # the clicked mask
        assert ((result.labels[t] == lab) == want).all()
    cell = result.report["prompts"]["per_cell"][4]
    assert cell["adopted_text_track"] == [0, 4] and cell["why_not_adopted"] is None


class ShrinkDemo(PointDemo):
    """`PointDemo` whose text prompt finds each disc as a small part of it (the mask eroded 3
    times), as a detector that under-segments. A click still finds the whole disc."""

    def _scene(self, f):
        return [
            (k, ndimage.binary_erosion(m, iterations=3)) for k, m in super()._scene(f)
        ]


def test_detect_click_point_picks_an_under_segmented_text_label():
    # P1, end to end: the text masks of the r=8 discs are 81 of 197 px (IoU 0.41 with the
    # clicked masks). Each cell takes the text label under its click point: no ring of the
    # clicked mask around a text mask, no cell "added", and cell 70000 (clicked on frame 5,
    # cell number 2 in the merge) keeps the text label's frames 0-4
    frames = movie(lambda t: [a(t), c(t)], r=8)
    text = track_video(ShrinkDemo(), frames, **DKW)
    text_a = int(text.labels[0][a(0)])
    assert text.tracks[text_a] == (0, T - 1)
    pts = [[5, 0, *c(0)], [70000, 5, *a(5)]]
    result = track_video(ShrinkDemo(), frames, points=pts, detect=True, **DKW)
    assert result.n_tracks == 2
    (lab,) = result.prompt_labels[70000]
    for t in range(T):
        want = text.labels[t] == text_a if t < 5 else fk.disc(SIZE, *a(t), 8)
        assert ((result.labels[t] == lab) == want).all()
    (lab_c,) = result.prompt_labels[5]
    assert all(
        ((result.labels[t] == lab_c) == fk.disc(SIZE, *c(t), 8)).all() for t in range(T)
    )
    merge = result.report["prompts"]["merge"]
    assert merge["cells_added"] == [] and merge["clipped"] == 0
    assert merge["auto_dropped"] == T + (T - 5)
    cell = result.report["prompts"]["per_cell"][70000]
    assert cell["adopted_text_track"] == [0, 4] and cell["clipped"] == 0


class OOMOnceDemo(MissDemo):
    """`MissDemo` whose first text propagation and first click propagation run out of GPU
    memory."""

    def __init__(self):
        super().__init__()
        self.oom = {"text", "click"}

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        path = "click" if state["objs"] else "text"
        if path in self.oom:
            self.oom.discard(path)
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return super().propagate_in_video(
            state, start_frame_idx, max_frame_num_to_track
        )


def test_detect_report_tags_retries_and_times_the_text_assembly():
    # clicked on frame 3: a backward sweep would have frames to track
    pts = [[1, 3, *a(3)]]
    result = track_video(OOMOnceDemo(), THREE, points=pts, detect=True, **DKW)
    # window 0 is a text window and a click window: the path tells the two retries apart
    assert result.report["fit"]["oom_retries"] == [
        {"window": 0, "frames_per_pass": 8, "path": "text"},
        {"window": 0, "frames_per_pass": 8, "path": "click"},
    ]
    # the retried click window is tracked forward only too: `reverse=False` reaches the retry
    passes = result.report["prompts"]["passes"]
    assert {p["sweep"] for ps in passes.values() for p in ps} == {"forward"}
    seconds = result.report["seconds"]
    assert list(seconds) == ["track", "text_assemble", "assemble", "total"]
    # the text-only and click-only reports do not change (the text-only run also runs the
    # object stages, which the click runs skip)
    for kw, secs in (
        (DKW, ["track", "assemble", "objects", "total"]),
        (dict(points=pts, **KW), ["track", "assemble", "total"]),
    ):
        other = track_video(OOMOnceDemo(), THREE, **kw)
        assert other.report["fit"]["oom_retries"] == [
            {"window": 0, "frames_per_pass": 8}
        ]
        assert list(other.report["seconds"]) == secs


def test_detect_requires_points():
    demo = MissDemo()
    with pytest.raises(ValueError, match="detect=True needs points"):
        track_video(demo, THREE, detect=True, **DKW)
    assert demo.n_init == 0
    with pytest.raises(ValueError, match="detect=True needs points"):
        run_sequence(demo, [], TrackingConfig(diameter=D), "nuclear", detect=True)


def test_detect_requires_a_text_prompt():
    demo = MissDemo()
    pts = [[1, 0, *a(0)]]
    # cell_diameter (in KW) does not remove the need: the text prompt finds the cells
    with pytest.raises(
        ValueError, match=r"text_prompt .* is required with detect=True"
    ):
        track_video(demo, THREE, points=pts, detect=True, **KW)
    assert demo.n_init == 0 and demo.clicks == []
    with pytest.raises(ValueError, match="detect=True needs the text prompt"):
        run_sequence(
            demo, THREE, TrackingConfig(diameter=D), None, points=pts, detect=True
        )


def test_detect_store_guard_counts_the_three_volumes():
    # the windows hold 0.0057 GiB and each 12 x 300 x 300 int32 volume 0.0040 GiB: the text
    # labels, the click labels and the output need 0.0177 GiB, more than 0.015 GiB (two
    # volumes would fit, 0.0137 GiB)
    kw = dict(DKW, max_store_gib=0.015)
    track_video(MissDemo(), THREE, **kw)  # the text path fits
    demo = MissDemo()
    with pytest.raises(MemoryError, match="output label volumes of detect=True"):
        track_video(demo, THREE, points=[[1, 0, *a(0)]], detect=True, **kw)
    assert demo.n_init == 0


def test_folder_runner_detect_needs_the_prompt(tmp_path):
    # "mydata" implies no prompt: detect mode needs one, also with a diameter, and it fails
    # before the model build (demo=None would build it from the empty Weights)
    seq = tmp_path / "mydata" / "01"
    fk.write_sequence(seq, list(THREE))
    pts = [[1, 0, *a(0)]]
    cfg = TrackingConfig(diameter=D, chunk_when_capped=0)
    with pytest.raises(ValueError, match="cannot derive the prompt"):
        track(seq, tmp_path / "o", Weights(), cfg, points=pts, detect=True)
    cfg = TrackingConfig(diameter=D, chunk_when_capped=0, prompt="nuclear")
    rep = track(
        seq,
        tmp_path / "RES",
        Weights(),
        cfg,
        demo=MissDemo(),
        verbose=False,
        points=pts,
        detect=True,
    )
    assert rep["prompt"] == "nuclear" and rep["prompts"]["merge"]["auto_dropped"] == T


REQ = ["--weights", "w.pt", "--backbone-ckpt", "b.pt", "--tracker-ckpt", "t.pt"]


def test_track_movie_cli_detect(tmp_path):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(
        path,
        np.stack(fk.blob_frames(10)),
        photometric="minisblack",
        metadata={"axes": "TYX"},
    )
    csv = tmp_path / "clicks.csv"
    csv.write_text(
        "cell,frame,y,x\n4,0,40,30\n"
    )  # cell A, which the detector finds too
    out = tmp_path / "out"
    argv = ["--input", str(path), "--output", str(out), *REQ, "--diameter", "12"]
    argv += ["--chunk-when-capped", "0", "--points", str(csv), "--detect"]
    assert run.main_movie(argv, prog="cellsam3 track-movie", demo=PointDemo()) == 0
    rep = json.loads((out / "report.json").read_text())
    assert (
        rep["prompt"] == "wholecell" and rep["prompts"]["merge"]["auto_dropped"] == 10
    )
    (lab,) = rep["prompts"]["per_cell"]["4"]["labels"]
    labels = tifffile.imread(out / "labels.tif")
    assert labels[0, 40, 30] == lab
    assert labels[0, 90, 90] not in (0, lab)  # cell B: the text track stays


@pytest.mark.parametrize("command", ["track", "track-movie"])
def test_detect_without_points_is_refused(tmp_path, capsys, command):
    main = run.main if command == "track" else run.main_movie
    argv = ["--input", str(tmp_path / "in"), "--output", str(tmp_path / "o"), *REQ]
    with pytest.raises(SystemExit) as e:
        main([*argv, "--prompt", "nuclear", "--detect"])
    assert e.value.code == 2
    assert "--detect needs --points" in capsys.readouterr().err


# ------------------------------------ Phase 1 large-cell working-resolution point prompts -----


class SizeRecordingPointDemo(PointDemo):
    """`PointDemo` that records the PIL `(width, height)` of every image passed to `init_state`."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.init_sizes: list[tuple[int, int]] = []

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self.init_sizes.extend(img.size for img in resource_path)
        return super().init_state(resource_path, offload_video_to_cpu)


class SizeRecordingMissDemo(MissDemo):
    """`MissDemo` that records the PIL `(width, height)` of every image passed to `init_state`."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.init_sizes: list[tuple[int, int]] = []

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self.init_sizes.extend(img.size for img in resource_path)
        return super().init_state(resource_path, offload_video_to_cpu)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union else 0.0


def _large_point_movie(n_frames: int = 8, size: int = 600, r: int = 20):
    """600 x 600 movie with r=20 discs:
    - `da`: stays in window 0
    - `dseam`: starts in windows 0 & 1 and crosses completely into window 1
    - `dunclicked`: sits in window 2 at y=520 (> work_h=305)
    """

    def da(t):
        return 80, 60 + 4 * t

    def dseam(t):
        return 80, 440 + 15 * t

    def dunclicked(t):
        return 520, 100

    frames = np.full((n_frames, size, size), 100, dtype=np.uint16)
    for t in range(n_frames):
        for fn in (da, dseam, dunclicked):
            frames[t][fk.disc(size, *fn(t), r)] = 3000
    return frames, da, dseam, dunclicked


def test_large_cell_click_only_scales_native_points_and_upsamples_masks():
    """Click-only `points=...` when `work_zoom < 1.0` (both tiled 600 x 600 with max_window_side=256
    and 1400 x 1400 with default max_window_side=1008)."""
    n_frames, size, r = 8, 600, 20
    frames, da, dseam, dunclicked = _large_point_movie(n_frames, size, r)

    # Native coordinates include x=440 (> work_w=305), testing native -> working scaling & seam stitch
    pts = [[1, 0, *da(0)], [2, 0, *dseam(0)]]
    demo = SizeRecordingPointDemo()
    result = track_video(
        demo,
        frames,
        points=pts,
        cell_diameter=40.0,
        max_window_side=256,
        chunk_when_capped=0,
        verbose=False,
    )
    assert demo.init_sizes and all(max(sz) <= 256 for sz in demo.init_sizes)
    assert result.labels.shape == (n_frames, size, size)
    assert result.report["native"] == [size, size]
    assert result.report["plan"]["side"] <= 256
    assert result.report["plan"]["native_side"] == 504 > 256
    assert 0.0 < result.report["plan"]["work_zoom"] < 1.0
    assert result.report["prompts"]["windows"] == {0: [1, 2], 1: [2]}
    assert result.n_tracks == 2 and set(result.prompt_labels) == {1, 2}
    (lab_a,) = result.prompt_labels[1]
    (lab_seam,) = result.prompt_labels[2]
    assert lab_a != lab_seam
    for t in range(n_frames):
        assert _iou(result.labels[t] == lab_a, fk.disc(size, *da(t), r)) > 0.90
        assert _iou(result.labels[t] == lab_seam, fk.disc(size, *dseam(t), r)) > 0.90
    assert (result.labels[:, *dunclicked(0)] == 0).all()

    # Also check 1400 x 1400 with cell_diameter=160.0 and default max_window_side=1008 (native_side=2016)
    big_t, big_sz, big_r = 4, 1400, 80
    big_frames = np.full((big_t, big_sz, big_sz), 100, dtype=np.uint16)
    for t in range(big_t):
        big_frames[t][fk.disc(big_sz, 1100, 1050 + 20 * t, big_r)] = 3000
        big_frames[t][fk.disc(big_sz, 300, 300, big_r)] = 3000
    big_demo = SizeRecordingPointDemo()
    big_res = track_video(
        big_demo,
        big_frames,
        points=[[7, 0, 1100, 1050]],
        cell_diameter=160.0,
        chunk_when_capped=0,
        verbose=False,
    )
    assert big_demo.init_sizes and all(max(sz) <= 1008 for sz in big_demo.init_sizes)
    assert big_res.labels.shape == (big_t, big_sz, big_sz)
    assert big_res.report["plan"]["side"] <= 1008
    assert big_res.report["plan"]["native_side"] == 2016 > 1008
    assert 0.0 < big_res.report["plan"]["work_zoom"] < 1.0
    (big_lab,) = big_res.prompt_labels[7]
    for t in range(big_t):
        gt_disc = fk.disc(big_sz, 1100, 1050 + 20 * t, big_r)
        assert _iou(big_res.labels[t] == big_lab, gt_disc) > 0.90
    assert (big_res.labels[:, 300, 300] == 0).all()


def test_large_cell_detect_mode_merges_and_upsamples_at_work_scale():
    """`points=..., detect=True` when `work_zoom < 1.0`: native clicks add a missed cell at
    (520, 520) (> work_shape) and adopt a text-tracked seam-crossing disc on a late click."""
    n_frames, size, r = 8, 600, 20
    frames, da, dseam, dunclicked = _large_point_movie(n_frames, size, r)
    sq_y, sq_x, sq_half = 520, 520, 20
    sq_gt = np.zeros((size, size), dtype=bool)
    sq_gt[sq_y - sq_half : sq_y + sq_half + 1, sq_x - sq_half : sq_x + sq_half + 1] = True
    frames[:, sq_gt] = 3000

    pts = [
        [9, 0, sq_y, sq_x],        # missed square cell at native (520, 520) > work_shape (305, 305)
        [4, 3, *dseam(3)],         # late click on text-detected seam-crossing cell
    ]
    demo = SizeRecordingMissDemo()
    result = track_video(
        demo,
        frames,
        points=pts,
        detect=True,
        text_prompt="nuclear",
        cell_diameter=40.0,
        max_window_side=256,
        chunk_when_capped=0,
        verbose=False,
    )
    assert demo.init_sizes and all(max(sz) <= 256 for sz in demo.init_sizes)
    assert result.labels.shape == (n_frames, size, size)
    assert result.report["native"] == [size, size]
    assert result.report["plan"]["side"] <= 256
    assert result.report["plan"]["native_side"] == 504 > 256
    assert 0.0 < result.report["plan"]["work_zoom"] < 1.0
    assert result.n_tracks == 4

    (lab_sq,) = result.prompt_labels[9]
    (lab_seam,) = result.prompt_labels[4]
    lab_a = int(result.labels[0][da(0)])
    lab_unc = int(result.labels[0][dunclicked(0)])
    assert len({lab_sq, lab_seam, lab_a, lab_unc}) == 4 and 0 not in {
        lab_sq,
        lab_seam,
        lab_a,
        lab_unc,
    }
    for t in range(n_frames):
        assert _iou(result.labels[t] == lab_sq, sq_gt) > 0.90
        assert _iou(result.labels[t] == lab_seam, fk.disc(size, *dseam(t), r)) > 0.90
        assert _iou(result.labels[t] == lab_a, fk.disc(size, *da(t), r)) > 0.90
        assert _iou(result.labels[t] == lab_unc, fk.disc(size, *dunclicked(t), r)) > 0.90

    merge = result.report["prompts"]["merge"]
    assert merge["cells_added"] == [9]
    assert result.report["prompts"]["per_cell"][4]["adopted_text_track"] == [0, 2]


def test_large_cell_out_of_bounds_native_clicks_raise_naming_native_shape():
    """Out-of-bounds native click coordinates fail before tracking and name the native (H, W)
    frame shape rather than the downscaled working shape."""
    from cellsam3.video.frames import preprocess_grays, to_gray01

    H, W = 600, 640
    frames = np.full((3, H, W), 100, dtype=np.uint16)
    kw = dict(
        cell_diameter=40.0,
        max_window_side=256,
        chunk_when_capped=0,
        verbose=False,
    )

    demo = SizeRecordingPointDemo()
    for bad_pt in (
        [[1, 0, H, 100]],
        [[1, 0, 100, W]],
        [[1, 0, -1, 100]],
    ):
        with pytest.raises(ValueError, match=rf"outside the {H}x{W} frame"):
            track_video(demo, frames, points=bad_pt, **kw)
        with pytest.raises(ValueError, match=rf"outside the {H}x{W} frame"):
            track_video(
                demo, frames, points=bad_pt, detect=True, text_prompt="nuclear", **kw
            )
    assert demo.n_init == 0 and demo.clicks == [] and demo.init_sizes == []

    # Direct run_sequence validation also names the native (H, W) shape before any init_state call
    prep = preprocess_grays([to_gray01(f) for f in frames])
    cfg = TrackingConfig(diameter=40.0, max_window_side=256, chunk_when_capped=0)
    with pytest.raises(ValueError, match=rf"outside the {H}x{W} frame"):
        run_sequence(demo, prep, cfg, None, verbose=False, points=[[1, 0, H, W - 1]])
    assert demo.n_init == 0 and demo.init_sizes == []

