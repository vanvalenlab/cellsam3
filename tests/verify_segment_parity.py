"""Compare `cellsam3.segment` with the public-release implementation on real images (GPU).

    python tests/verify_segment_parity.py --checkpoint soup_15_34.pt \
        --public-release /path/to/public-release/checkout \
        --nuclear HOECHST1.tiff [--second CD45.tiff] [--y 4000 --x 4000]

Crops a 1008 px window (one channel, and two channels when `--second` is given) and a 2000 px
window (tiled). Each implementation runs in its own process, because both packages are named
`cellsam3`. The script prints, per crop: whether the preprocessed window, the query scores and
the mask logits are identical; the cell counts; and whether the label maps are the same
partition. Needs SAM 3, torch and a CUDA GPU. Not collected by pytest.

Expected on soup_15_34.pt (2026-10-20): the single windows are bit-identical. The tiled crop
differs only in paint order: public-release `segment_large` paints a tile's masks in query
order, while `segment` paints the higher score first, as both single-window paths do.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

RUN = r'''
import sys
which, crops_path, out, ckpt = sys.argv[1:5]
if which == "pub":
    sys.path.insert(0, sys.argv[5])
import numpy as np, cellsam3, cellsam3.model as cm
crops = dict(np.load(crops_path))
res = {}
if which == "ours":
    import torch
    m = cellsam3.load_model(ckpt, device="cuda")
    seg = lambda img, thr: cellsam3.segment(m, img, score_threshold=thr)
else:
    m = cellsam3.load_model(ckpt, device="cuda", interactive=False)
    seg = lambda img, thr: (cellsam3.segment_large if max(img.shape[:2]) > 1008
                            else cellsam3.segment)(m, img, score_threshold=thr)
for name, img in crops.items():
    for thr in (0.5, 0.6):
        res[f"{name}_lab{thr}"] = seg(img, thr)
    if max(img.shape[:2]) > 1008:
        continue
    if which == "ours":
        u8 = cm.preprocess_like_training(cm.to_three_channel(img))
        x = torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
        with torch.no_grad():
            cl, ml = cm._run_model(m, (x - 0.5) / 0.5, "wholecell", "cuda")
        scores = cl[0].float().clamp(-10, 10).sigmoid().max(-1)[0]
        logits = ml[0].float().clamp(-10, 10)
    else:
        u8 = cm._preprocess_like_training(cm._to_three_channel(img))
        logits, scores = cm._forward(m, cm._normalize_chw(u8), "wholecell", "cuda", 288)
    res[f"{name}_u8"] = u8
    res[f"{name}_scores"] = scores.cpu().numpy()
    res[f"{name}_logits"] = logits.cpu().numpy()
np.savez(out, **res)
'''


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True when `a` and `b` are the same instance map up to relabelling."""
    if ((a > 0) != (b > 0)).any():
        return False
    pairs = np.unique(np.stack([a[a > 0], b[b > 0]]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--public-release", required=True, help="checkout of branch public-release")
    ap.add_argument("--nuclear", required=True, help="2D image, the first channel")
    ap.add_argument("--second", default=None, help="2D image, the second (main) channel")
    ap.add_argument("--y", type=int, default=0)
    ap.add_argument("--x", type=int, default=0)
    a = ap.parse_args(argv)

    import tifffile

    nuc = tifffile.imread(a.nuclear)
    win = np.s_[a.y : a.y + 1008, a.x : a.x + 1008]
    crops = {"one_channel": nuc[win], "tiled": nuc[a.y : a.y + 2000, a.x : a.x + 2000]}
    if a.second:
        crops["two_channel"] = np.stack([nuc[win], tifffile.imread(a.second)[win]], -1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savez(tmp / "crops.npz", **crops)
        (tmp / "run.py").write_text(RUN)
        out = {}
        for which in ("ours", "pub"):
            cmd = [sys.executable, str(tmp / "run.py"), which, str(tmp / "crops.npz"),
                   str(tmp / f"{which}.npz"), a.checkpoint, a.public_release]
            subprocess.run(cmd, check=True, cwd=tmp)
            out[which] = np.load(tmp / f"{which}.npz")
        ours, pub = out["ours"], out["pub"]
        ok = True
        for name in crops:
            if f"{name}_u8" in ours:
                same = {k: np.array_equal(ours[f"{name}_{k}"], pub[f"{name}_{k}"])
                        for k in ("u8", "scores", "logits")}
                print(f"{name}: identical {same}")
                ok &= all(same.values())
            for thr in (0.5, 0.6):
                x, y = ours[f"{name}_lab{thr}"], pub[f"{name}_lab{thr}"]
                part = same_partition(x, y)
                print(f"{name} thr {thr}: cells {len(np.unique(x)) - 1} vs "
                      f"{len(np.unique(y)) - 1}, same partition {part}")
                ok &= part or name == "tiled"  # tiled: paint order differs, see docstring
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
