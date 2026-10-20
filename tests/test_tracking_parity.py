"""The array API reproduces the pre-refactor folder tracker exactly.

`fixtures/golden_tracking.npz` was written by `make_golden_tracking.py` from the folder-based
code (commit 19541dd). Each case is checked three ways: `track_video` on the arrays, its
`write_ctc` output read back, and the folder runner `run.track`, which the CLI uses.
`make_golden_tracking.py` imports the removed `tracking` package, so its case settings are
repeated here; the frames come from the fixture.
"""

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from test_tracking_lineage import tiny_ckpt
from test_tracking_sequence import ImageDemo

from cellsam3.video import (
    LineageConfig,
    TrackingConfig,
    Weights,
    track_video,
    write_ctc,
)
from cellsam3.video.run import track

GOLDEN = np.load(fk.ROOT / "tests" / "fixtures" / "golden_tracking.npz")

# as in make_golden_tracking.py: name -> (lineage, config extras)
CFG = dict(diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0)
CASES = {
    "blob": (False, {}),
    "blob_lineage": (True, {}),
    "grid": (False, {}),
    "grid_chunked": (False, dict(chunk_frames=5)),
    "gap_short": (False, {}),
    "gap_long": (False, {}),
    "gap_bridge": (False, dict(chunk_frames=10)),
    "gap_split": (False, dict(chunk_frames=10)),
}


class GoldenDemo(ImageDemo):
    """`ImageDemo` plus the hook the chunked modes wrap (never called by the fake)."""

    def run_backbone_and_detection(self, *a, **k):
        raise AssertionError("not used by the fake")


def golden(name):
    return GOLDEN[f"{name}_frames"], GOLDEN[f"{name}_masks"], GOLDEN[f"{name}_rows"]


def config(name):
    return TrackingConfig(**CFG, **CASES[name][1])


def read_res(res):
    masks = np.stack([tifffile.imread(p) for p in sorted(res.glob("mask*.tif"))])
    rows = np.array(
        [
            [int(v) for v in ln.split()]
            for ln in (res / "res_track.txt").read_text().splitlines()
        ],
        dtype=np.int64,
    ).reshape(-1, 4)
    return masks, rows


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return tiny_ckpt(tmp_path_factory.mktemp("ck") / "ck.pt")


@pytest.mark.parametrize("name", list(CASES))
def test_track_video_and_write_ctc_match_the_golden_outputs(name, ckpt, tmp_path):
    frames, masks, rows = golden(name)
    lineage = str(ckpt) if CASES[name][0] else None
    result = track_video(
        GoldenDemo(),
        frames,
        config=config(name),
        lineage=lineage,
        lineage_config=LineageConfig(bias=-1e4),
        verbose=False,
    )
    assert result.labels.dtype == np.int32 and result.labels.shape == masks.shape
    np.testing.assert_array_equal(result.labels, masks)
    np.testing.assert_array_equal(result.rows, rows)
    assert result.tracks == {int(i): (int(b), int(e)) for i, b, e, _ in rows}
    assert result.parents == {int(i): int(p) for i, _, _, p in rows}
    # the lineage case has divisions, the others none
    assert bool((rows[:, 3] > 0).any()) == bool(lineage)

    out = write_ctc(result, tmp_path / "RES")
    got_masks, got_rows = read_res(out)
    assert got_masks.dtype == np.uint16
    np.testing.assert_array_equal(got_masks, masks)
    np.testing.assert_array_equal(got_rows, rows)
    assert sorted(p.name for p in out.glob("mask*.tif"))[0] == "mask000.tif"


@pytest.mark.parametrize("name", list(CASES))
def test_the_list_input_matches_the_array_input(name, ckpt):
    frames, masks, rows = golden(name)
    result = track_video(
        GoldenDemo(),
        list(frames),
        config=config(name),
        lineage=str(ckpt) if CASES[name][0] else None,
        lineage_config=LineageConfig(bias=-1e4),
        verbose=False,
    )
    np.testing.assert_array_equal(result.labels, masks)
    np.testing.assert_array_equal(result.rows, rows)


@pytest.mark.parametrize("name", list(CASES))
def test_the_folder_runner_matches_the_golden_outputs(name, ckpt, tmp_path):
    frames, masks, rows = golden(name)
    seq = tmp_path / name / "01"
    fk.write_sequence(seq, list(frames))
    res = tmp_path / name / "RES"
    weights = Weights(lineage=str(ckpt) if CASES[name][0] else None)
    track(
        seq,
        res,
        weights,
        config(name),
        LineageConfig(bias=-1e4),
        demo=GoldenDemo(),
        verbose=False,
    )
    got_masks, got_rows = read_res(res)
    np.testing.assert_array_equal(got_masks, masks)
    np.testing.assert_array_equal(got_rows, rows)
