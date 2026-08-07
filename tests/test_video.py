"""Self-contained video geometry / stitching tests (no model, no weights, no dataset files).

Same approach as ``test_tiling``: a "perfect tracker" whose correct answer is known. Synthetic
tracks are painted into a frame sequence, cropped into the window plan — which is exactly what
a per-window tracker that made no mistakes would emit — and the stitcher plus assembly must
give back a bijection with the ground-truth tracks. Anything lost is OUR loss, not the model's.

⚠️ A known blind spot, recorded so nobody trusts this test further than it goes: a perfect
tracker's tracklets have MATCHED LIFESPANS by construction. A stitcher defect that only shows
up when two tracklets of the same cell live for different lengths is invisible here — that
exact bug shipped once and this test passed throughout. `test_stitch_unequal_lifespans` below
is the direct check that the earlier version lacked.
"""

import numpy as np
import pytest

from cellsam3.video import (Window, plan_windows, read, paste, uncovered_pixels,
                            prepare_sequence, to_corpus_layout)
from cellsam3.video.stitching import WindowTracks, assemble_frames, stitch_windows


# ----------------------------------------------------------------------------
# Synthetic scene
# ----------------------------------------------------------------------------
def make_tracks(h=700, w=900, n=40, radius=13, frames=12, drift=1.2, seed=0):
    """(T, H, W) int32 label volume of disks that drift slowly, ids stable across frames."""
    rng = np.random.default_rng(seed)
    cy = rng.uniform(radius + 2, h - radius - 2, n)
    cx = rng.uniform(radius + 2, w - radius - 2, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    yy, xx = np.mgrid[0:h, 0:w]
    vol = np.zeros((frames, h, w), np.int32)
    for t in range(frames):
        for i in range(n):
            y = cy[i] + drift * t * np.sin(ang[i])
            x = cx[i] + drift * t * np.cos(ang[i])
            vol[t][(yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2] = i + 1
    return vol


def perfect_windows(vol, plan):
    """The ground truth cropped into the window plan: a per-window tracker that is never wrong."""
    out = []
    for i, win in enumerate(plan.windows):
        crops = [read(vol[t], win) for t in range(len(vol))]
        ids = np.unique(np.concatenate([np.unique(c) for c in crops]))
        ids = ids[ids != 0]
        lut = np.zeros(int(ids.max()) + 1 if ids.size else 1, np.uint16)
        lut[ids] = np.arange(1, len(ids) + 1, dtype=np.uint16)
        labels = np.stack([lut[c] for c in crops])
        out.append(WindowTracks(i, win, labels, [int(v) for v in ids]))
    return out


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("h,w,diam", [(700, 900, 26), (512, 512, 120), (576, 720, 14),
                                      (1010, 1010, 20), (782, 1200, 70)])
def test_plan_covers_every_pixel(h, w, diam):
    plan = plan_windows(h, w, diam)
    assert uncovered_pixels(plan) == 0
    # every dataset lands in the trained band, which is the entire point of windowing
    assert 60.0 <= plan.apparent_diameter <= 100.0


def test_window_round_trip_is_exact():
    """read -> paste is an identity on the covered region, with no resampling anywhere."""
    vol = make_tracks(frames=1)
    lab = vol[0]
    plan = plan_windows(*lab.shape, 26)
    back = np.zeros_like(lab)
    for win in plan.windows:
        paste(back, read(lab, win), win)
    assert np.array_equal(back, lab)


def test_oversized_window_is_zero_padded_not_out_of_bounds():
    """Cells larger than target want a window bigger than the frame. That must be legal."""
    lab = np.zeros((512, 512), np.int32)
    lab[200:300, 200:300] = 7
    plan = plan_windows(512, 512, 120.0)          # side = 1008*120/80 = 1512 > 512
    assert plan.n_windows == 1
    win = plan.windows[0]
    assert win.side > 512 and win.y < 0 and win.x < 0
    crop = read(lab, win)
    assert crop.shape == (win.side, win.side)
    assert (crop == 7).sum() == (lab == 7).sum()  # nothing lost, nothing invented


def test_overlap_below_one_cell_is_rejected():
    """A seam narrower than a cell makes cross-window identity unrecoverable; say so loudly."""
    with pytest.raises(AssertionError, match="overlap"):
        plan_windows(2000, 2000, 26, overlap=0.01)


# ----------------------------------------------------------------------------
# Stitching
# ----------------------------------------------------------------------------
def test_stitch_recovers_exactly_the_ground_truth_tracks():
    vol = make_tracks()
    n_true = len(set(np.unique(vol).tolist()) - {0})
    plan = plan_windows(vol.shape[1], vol.shape[2], 26)
    assert plan.tiled, "this test is about seams; pick a diameter that tiles"

    windows = perfect_windows(vol, plan)
    mapping, audit = stitch_windows(windows)
    assert audit["tracks"] == n_true, (
        f"{audit['tracklets']} tracklets over {audit['seams']} seams collapsed to "
        f"{audit['tracks']}, expected {n_true}")

    # and the assembled frames are a bijection with the truth, frame by frame
    for t, canvas in assemble_frames(windows, mapping, plan, len(vol)):
        truth, got = vol[t], canvas
        assert len(set(np.unique(got).tolist()) - {0}) == \
               len(set(np.unique(truth).tolist()) - {0})
        # a consistent relabelling, not a coincidence of counts
        pairs = {(int(a), int(b)) for a, b in
                 zip(truth[truth > 0].ravel(), got[truth > 0].ravel())}
        assert len(pairs) == len({a for a, _ in pairs}), f"frame {t}: ids are not a bijection"


def test_stitch_unequal_lifespans():
    """Two tracklets of the SAME cell that live for different lengths must still merge.

    This is the case the perfect-tracker test structurally cannot reach, and the case a real
    tracker produces constantly: one window loses the cell early, its neighbour keeps it. An
    IoU computed over the whole sequence rather than over the frames both were present on tops
    out at (shared frames / total frames) and silently fails the threshold.
    """
    T, side = 40, 200
    a = np.zeros((T, side, side), np.uint16)
    b = np.zeros((T, side, side), np.uint16)
    a[:12, 80:120, 80:120] = 1        # window A sees the cell for 12 frames
    b[:, 80:120, 80:120] = 1          # window B sees the same cell for all 40
    wa = WindowTracks(0, Window(0, 0, side), a, [1])
    wb = WindowTracks(1, Window(0, 0, side), b, [1])   # fully overlapping windows
    mapping, audit = stitch_windows([wa, wb])
    assert audit["tracks"] == 1, (
        f"a 12-frame tracklet and a 40-frame tracklet of the same cell stayed separate "
        f"({audit['tracks']} tracks) -- the IoU denominator is counting frames where only one "
        f"of them was present")


def test_stitch_refuses_a_passing_coincidence():
    """Two long-lived cells that coincide on ONE frame must not be merged.

    This is the case ``min_coobs`` exists for: B drifts through A's position on frame 20 and
    away again. Both live the whole sequence, so the lifetime cap does not relax the
    requirement, and one frame of agreement is not evidence of identity.
    """
    T, side = 40, 200
    a = np.zeros((T, side, side), np.uint16)
    b = np.zeros((T, side, side), np.uint16)
    for t in range(T):
        a[t, 80:120, 80:120] = 1                       # A sits still
        y = 80 + (20 - t) * 12                         # B passes through A on frame 20
        if 0 <= y < side - 40:
            b[t, y:y + 40, 80:120] = 1
    wa = WindowTracks(0, Window(0, 0, side), a, [1])
    wb = WindowTracks(1, Window(0, 0, side), b, [1])
    _, audit = stitch_windows([wa, wb], min_coobs=3)
    assert audit["tracks"] == 2, "one frame of overlap is not evidence of identity"


def test_stitch_absorbs_a_short_tracklet_on_its_only_frame():
    """A tracklet that exists for ONE frame is merged on that frame, and that is intended.

    The co-observation floor is capped by the shorter tracklet's own lifetime, so a demand of
    three frames is not made of a tracklet that only ever had one. Without the cap, real
    merges are refused for being short rather than for being wrong -- measured at six lost
    merges on the perfect-tracker scene. The IoU threshold is what rejects a short tracklet
    that does not actually agree; see the test below.
    """
    T, side = 40, 200
    a = np.zeros((T, side, side), np.uint16)
    b = np.zeros((T, side, side), np.uint16)
    a[:, 80:120, 80:120] = 1
    b[20, 80:120, 80:120] = 1                          # same cell, seen once by this window
    wa = WindowTracks(0, Window(0, 0, side), a, [1])
    wb = WindowTracks(1, Window(0, 0, side), b, [1])
    _, audit = stitch_windows([wa, wb], min_coobs=3)
    assert audit["tracks"] == 1


def test_stitch_refuses_a_short_tracklet_that_does_not_agree():
    """The escape hatch for short tracklets is not an escape hatch from the IoU threshold."""
    T, side = 40, 200
    a = np.zeros((T, side, side), np.uint16)
    b = np.zeros((T, side, side), np.uint16)
    a[:, 80:120, 80:120] = 1
    b[20, 110:150, 80:120] = 1                         # 25% overlap, below the 0.5 default
    wa = WindowTracks(0, Window(0, 0, side), a, [1])
    wb = WindowTracks(1, Window(0, 0, side), b, [1])
    _, audit = stitch_windows([wa, wb], min_coobs=3)
    assert audit["tracks"] == 2


# ----------------------------------------------------------------------------
# Frame preparation
# ----------------------------------------------------------------------------
def test_contrast_is_frozen_across_the_sequence():
    """A frame that brightens must NOT be renormalised back -- that is the flicker to avoid."""
    frames = [np.full((32, 32), 0.2, np.float32) for _ in range(6)]
    frames[3][:] = 0.6
    out = prepare_sequence(frames, channel=2, apply_clahe=False)
    means = [f[..., 2].mean() for f in out]
    assert means[3] > means[0] + 50, (
        "the bright frame came back at the same level as the others, so the stretch is being "
        "recomputed per frame and real intensity change is being erased")


def test_corpus_layout_leaves_other_channels_empty():
    img = to_corpus_layout(np.full((8, 8), 0.5, np.float32), channel=1)
    assert img.shape == (8, 8, 3)
    assert img[..., 0].max() == 0 and img[..., 2].max() == 0
    assert np.allclose(img[..., 1], 0.5)
