"""Write tests/fixtures/golden_tracking.npz from the pre-refactor folder-based tracker.

Run once at commit 19541dd (before the array API) with `python tests/make_golden_tracking.py`.
`test_tracking_parity.py` checks that the array API reproduces these outputs exactly.

This is the record of how the fixture was made; it does not run on later commits: the
`tracking` package and `test_tracking_lineage.py` (its `tiny_ckpt`, a v3 lineage checkpoint,
for the `blob_lineage` case) exist only at that commit. Do not regenerate the fixture.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_tracking_fakes as fk  # noqa: E402
from test_tracking_lineage import tiny_ckpt  # noqa: E402
from test_tracking_sequence import ImageDemo  # noqa: E402

from tracking import LineageConfig, TrackingConfig, Weights  # noqa: E402
from tracking.run import track  # noqa: E402

class GoldenDemo(ImageDemo):
    """`ImageDemo` plus the hook the chunked modes wrap (never called by the fake)."""

    def run_backbone_and_detection(self, *a, **k):
        raise AssertionError("not used by the fake")


CFG = dict(diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0)


def grid_frames(n=12, size=360, step=40):
    """A grid of drifting discs: big enough for several windows and their seams."""
    frames = []
    for t in range(n):
        img = np.full((size, size), 100, "uint16")
        for cy in range(20, size - 10, step):
            for cx in range(20, size - 10, step):
                img[fk.disc(size, cy + 0.3 * t, cx + 0.5 * t, 7)] = 3000
        frames.append(img)
    return frames


def gap_frames(n=30, size=128, gap=(10, 12)):
    """`blob_frames` with the right cell B missing on frames gap[0]..gap[1]-1. `ImageDemo` keys
    cells left to right, so B keeps its tracker id across the gap; a short gap is filled, a long
    one (> bridge_max_gap) splits the track."""
    frames = fk.blob_frames(n, size)
    for t in range(*gap):
        img = np.full((size, size), 100, "uint16")
        img[fk.disc(size, 40, 30 + t * 0.5, 9)] = 3000
        frames[t] = img
    return frames


CASES = {
    "blob": (lambda: fk.blob_frames(30, divide_at=15), False, {}),
    "blob_lineage": (lambda: fk.blob_frames(30, divide_at=15), True, {}),
    "grid": (grid_frames, False, {}),
    "grid_chunked": (grid_frames, False, dict(chunk_frames=5)),
    "gap_short": (lambda: gap_frames(gap=(10, 12)), False, {}),
    "gap_long": (lambda: gap_frames(gap=(8, 20)), False, {}),
    # the gap spans a re-initialisation, so B comes back under a new id: bridged / not bridged
    "gap_bridge": (lambda: gap_frames(gap=(9, 12)), False, dict(chunk_frames=10)),
    "gap_split": (lambda: gap_frames(gap=(5, 18)), False, dict(chunk_frames=10)),
}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ck = tiny_ckpt(tmp / "ck.pt")
        for name, (make, lineage, extra) in CASES.items():
            seq = tmp / name / "01"
            frames = make()
            fk.write_sequence(seq, frames)
            res = tmp / name / "RES"
            track(seq, res, Weights(lineage=str(ck) if lineage else None),
                  TrackingConfig(**CFG, **extra), LineageConfig(bias=-1e4),
                  demo=GoldenDemo(), verbose=False)
            masks = np.stack([tifffile.imread(p) for p in sorted(res.glob("mask*.tif"))])
            rows = np.array([[int(v) for v in ln.split()]
                             for ln in (res / "res_track.txt").read_text().splitlines()],
                            dtype=np.int64).reshape(-1, 4)
            out[f"{name}_frames"] = np.stack(frames)
            out[f"{name}_masks"] = masks
            out[f"{name}_rows"] = rows
            print(name, masks.shape, len(rows), "tracks", int((rows[:, 3] > 0).sum()), "with parent")
    np.savez_compressed(Path(__file__).parent / "fixtures" / "golden_tracking.npz", **out)


if __name__ == "__main__":
    main()
