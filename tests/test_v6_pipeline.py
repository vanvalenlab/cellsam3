"""T5: the whole v6 object + lineage step against the reference driver, end to end.

`cellsam3.video.pipeline.objects_and_lineage` (with `detections.detection_maps` before it) must
give the byte-identical output of the reference `python -m cleanroom.l141_challenge` (training
repo `CELLSAM3_TRAINING_REPO`, default `/data/xwang3/Projects/cellsam3-training`; the tests skip
when it is absent). The inputs are synthetic: a tracker RES (moving, dividing, merging and
appearing discs, a division in the last two frames, a TRK blob that the detections split at
T-2 / T-1), detection windows with noise, dropped cells, overlapping windows and a frame with
no detection (written with `detections.write_shard_npz`), raw `t*.tif` frames, and a lineage
bundle of random weights (`v6_bundle.make_random_bundle`, with norms from the candidates). The
reference runs as a subprocess, as the v6 package runs it, both with and without `--df-no-det`.

A second test runs the same stages through `track_video` with a stand-in predictor
(`test_v6_detections.DetDemo`) and checks that they run and that the output is a valid CTC
result.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from v6_bundle import make_random_bundle  # noqa: E402

from cellsam3.video import detections as dt  # noqa: E402
from cellsam3.video import objects as ob  # noqa: E402
from cellsam3.video.frames import read_gray_raw  # noqa: E402
from cellsam3.video.lineage.p5_cands import build_cands, cands_view, load_config  # noqa: E402
from cellsam3.video.pipeline import objects_and_lineage  # noqa: E402
from cellsam3.video.window import Window, plan_windows  # noqa: E402
from cellsam3.video.windowtrack import Shard  # noqa: E402

tifffile = pytest.importorskip("tifffile")
TR = Path(
    os.environ.get("CELLSAM3_TRAINING_REPO", "/data/xwang3/Projects/cellsam3-training")
)
H, W, T = 160, 176, 14


def _disc(cy, cx, r):
    yy, xx = np.ogrid[:H, :W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


# ------------------------------------------------------------------ synthetic sequence --------
def make_inputs(seed=0):
    """`(trk, rows, det_full, raw)`: TRK labels with divisions at t=6 and T-2, a merge, cells
    that appear, leave and move; DET = the TRK cells (jittered) plus DET-only cells, the TRK
    blob 3 split into two cells at T-2, T-1, and a free cell next to cell 12 at T-1."""
    rng = np.random.default_rng(seed)
    trk = np.zeros((T, H, W), np.uint16)
    det = [[] for _ in range(T)]
    lit = np.zeros((T, H, W), bool)

    def put(lab, t, m, d=True):
        trk[t][m & (trk[t] == 0)] = lab
        lit[t] |= m
        if d:
            j = tuple(int(v) for v in rng.integers(-1, 2, 2))
            det[t].append(np.roll(m, j, axis=(0, 1)))

    def put_det(t, m):
        det[t].append(m)
        lit[t] |= m

    for t in range(T):
        # 1 moves right, divides into 2 / 4 at t=6
        if t < 6:
            put(1, t, _disc(40, 20 + 2 * t, 9 + 0.3 * t))
        else:
            d = 5 + 2 * (t - 6)
            put(2, t, _disc(40 - d, 32 + t, 7))
            put(4, t, _disc(40 + d, 32 + t, 7))
        # 5 divides at T-2 into 6 / 7 (a division in the last two frames)
        if t < T - 2:
            put(5, t, _disc(115, 40, 9 + 0.2 * t))
        else:
            d = 6 + 3 * (t - (T - 2))
            put(6, t, _disc(115, 40 - d, 7))
            put(7, t, _disc(115, 40 + d, 7))
        # 8 and 9 approach and merge into 10 at t=7 (DET keeps two cells)
        if t < 7:
            put(8, t, _disc(120 - 2 * t, 110, 7))
            put(9, t, _disc(90 + 2 * t, 140, 7))
        else:
            put(10, t, _disc(110, 125, 10), d=False)
            put_det(t, _disc(110, 117, 6))
            put_det(t, _disc(110, 133, 6))
        # 11 appears at t=4 and moves
        if t >= 4:
            put(11, t, _disc(75, 100 + t, 8))
        # 12 stays; 3 is one disc, then a blob that DET sees as two cells at T-2, T-1
        put(12, t, _disc(20, 140, 8))
        if t < T - 2:
            put(3, t, _disc(75, 40, 8))
        else:
            put(3, t, _disc(75, 33, 6) | _disc(75, 47, 6), d=False)
            put_det(t, _disc(75, 33, 5))
            put_det(t, _disc(75, 47, 5))
        # 13 leaves the frame across the right border
        put(13, t, _disc(150, W - 10 + 3 * t, 8))
        # a DET-only cell at t=3..5
        if 3 <= t <= 5:
            put_det(t, _disc(55, 160 - 2 * (t - 3), 5))
    put_det(T - 1, _disc(20, 158, 6))  # a free cell next to 12 at T-1

    full = np.zeros((T, H, W), np.int64)
    for t in range(T):
        for j, o in enumerate(rng.permutation(len(det[t]))):
            full[t][det[t][o]] = j + 1
    raw = np.zeros((T, H, W), np.float32)
    for t in range(T):
        raw[t] = lit[t] * 900.0 + rng.normal(200, 40, (H, W))
    raw = np.clip(np.round(raw), 0, 65535).astype(np.uint16)
    rows = []
    for lab in np.unique(trk[trk > 0]).tolist():
        ts = [t for t in range(T) if (trk[t] == lab).any()]
        rows.append((lab, ts[0], ts[-1], 0))
    return trk, np.array(rows, np.int64), full, raw


def window_dets(full, w: Window, rng, drop_p=0.1):
    """One window's detection volume: the DET scene cropped into the window (zero-padded),
    some cells dropped, small noise blobs added, labels 1..K in a random order (later wins)."""
    out = np.zeros((T, w.side, w.side), np.uint16)
    for t in range(T):
        crop = np.zeros((w.side, w.side), np.int64)
        y0, x0 = max(0, w.y), max(0, w.x)
        y1, x1 = min(H, w.y + w.side), min(W, w.x + w.side)
        crop[y0 - w.y : y1 - w.y, x0 - w.x : x1 - w.x] = full[t, y0:y1, x0:x1]
        ms = [
            crop == k
            for k in np.unique(crop[crop > 0]).tolist()
            if rng.random() >= drop_p
        ]
        for _ in range(int(rng.integers(0, 2))):
            m = np.zeros((w.side, w.side), bool)
            cy, cx = rng.integers(0, w.side, 2)
            m[cy : cy + 3, cx : cx + 3] = True
            ms.append(m)
        if t == 1:
            ms = []  # a frame without detections
        for j, o in enumerate(rng.permutation(len(ms))):
            out[t][ms[o]] = j + 1
    return out


def make_shards(full, seed=0):
    rng = np.random.default_rng(seed + 100)
    plan = plan_windows(H, W, 8.0, overlap=0.4)
    shards = [
        Shard(
            index=i,
            window=w,
            labels=np.zeros((T, w.side, w.side), np.uint16),
            local_to_obj=[],
            n_objects_per_frame=[0] * T,
            overlap_pixels=0,
            dets=window_dets(full, w, rng),
        )
        for i, w in enumerate(plan.windows)
    ]
    return plan, shards


def make_bundle(cfg, cands):
    """A random-weight bundle with norms from the candidates. On this sequence its split
    weights `pair - null` lie around 0 (about -0.2..0.4): the greedy decode chooses divisions,
    and a decode bias of 0.3 changes the choice, so the test sees a wrong bias or a logit
    that differs between the two processes."""
    return make_random_bundle(None, cfg["cand"], seed=3, cands=cands)


# ------------------------------------------------------------------ files for the reference ---
def write_inputs(root: Path, trk, rows, raw, plan, shards):
    res, img = root / "trk", root / "img"
    res.mkdir(parents=True)
    img.mkdir()
    for t in range(T):
        tifffile.imwrite(str(res / f"mask{t:03d}.tif"), trk[t], compression="zlib")
        tifffile.imwrite(str(img / f"t{t:03d}.tif"), raw[t])
    (res / "res_track.txt").write_text(
        "".join(f"{a} {b} {c} {p}\n" for a, b, c, p in rows.tolist())
    )
    shard = dt.write_shard_npz(
        root / "DS__01.npz",
        shards,
        plan,
        [f"t{t:03d}" for t in range(T)],
        {"prompt": "nuclear"},
    )
    return res, img, Path(shard)


def read_res(d: Path):
    ps = sorted(d.glob("mask*.tif"))
    vol = np.stack([tifffile.imread(str(p)) for p in ps])
    rows = [
        tuple(int(x) for x in ln.split())
        for ln in (d / "res_track.txt").read_text().splitlines()
        if ln.strip()
    ]
    return vol, np.array(rows, np.int64).reshape(-1, 4)


def run_reference(root: Path, res, img, shard, cfg_path, ckpt, name, df_no_det):
    out = root / f"{name}_RES"
    cmd = [
        sys.executable,
        "-m",
        "cleanroom.l141_challenge",
        "--res",
        str(res),
        "--shards",
        str(shard),
        "--img",
        str(img),
        "--out",
        str(out),
        "--lineage-config",
        str(cfg_path),
        "--lineage-ckpt",
        str(ckpt),
        "--work",
        str(root / f"_work_{name}"),
        "--report",
        str(root / f"{name}.json"),
    ]
    if df_no_det:
        cmd.append("--df-no-det")
    env = dict(os.environ, PYTHONPATH=str(TR))
    p = subprocess.run(
        cmd, cwd=str(TR), env=env, capture_output=True, text=True, timeout=900
    )
    assert p.returncode == 0, (
        f"reference failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    )
    return read_res(out), json.loads((root / f"{name}.json").read_text())


# ------------------------------------------------------------------ fixtures ------------------
@pytest.fixture(scope="module")
def case(tmp_path_factory):
    if not (TR / "cleanroom" / "l141_challenge.py").is_file():
        pytest.skip(f"training repo not found at {TR} (set CELLSAM3_TRAINING_REPO)")
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("v6pipe")
    trk, rows, full, raw_u16 = make_inputs()
    plan, shards = make_shards(full)
    assert plan.n_windows >= 4
    res, img, shard = write_inputs(root, trk, rows, raw_u16, plan, shards)
    raw = np.stack([read_gray_raw(img / f"t{t:03d}.tif") for t in range(T)])
    det = dt.detection_maps([(s.window, s.dets) for s in shards], H, W, T)
    cfg = load_config()
    term, term_rows, _ = ob.admit_terminal(trk, rows, det, raw)
    cands = cands_view(build_cands(term, term_rows, raw, cfg["cand"]))
    ckpt = root / "bundle.pt"
    import torch

    torch.save(make_bundle(cfg, cands), str(ckpt))
    cfg_path = root / "lineage_p5.json"
    cfg_path.write_text(json.dumps(cfg))
    return {
        "root": root,
        "trk": trk,
        "rows": rows,
        "det": det,
        "raw": raw,
        "res": res,
        "img": img,
        "shard": shard,
        "ckpt": ckpt,
        "cfg_path": cfg_path,
        "cfg": cfg,
    }


# ------------------------------------------------------------------ equivalence --------------
@pytest.mark.parametrize("df_no_det", [False, True], ids=["det", "df-no-det"])
def test_pipeline_equals_the_reference_driver(case, df_no_det):
    name = "nodet" if df_no_det else "det"
    (want, want_rows), rep = run_reference(
        case["root"],
        case["res"],
        case["img"],
        case["shard"],
        case["cfg_path"],
        case["ckpt"],
        name,
        df_no_det,
    )
    labels, rows, info = objects_and_lineage(
        case["trk"],
        case["rows"],
        case["det"],
        case["raw"],
        bundle=case["ckpt"],
        lineage_cfg=case["cfg_path"],
        df_no_det=df_no_det,
        verbose=False,
    )
    assert labels.dtype == want.dtype == np.uint16 and labels.shape == want.shape
    assert np.array_equal(labels, want), f"{int((labels != want).sum())} pixels differ"
    assert np.array_equal(rows, want_rows)
    # the comparison is not vacuous: the admission changed the last frames and the lineage
    # chose divisions that reach the output
    assert (
        info["mode"] == "hybrid"
        and info["admission"]["family"] == rep["family"] == "trk_term"
    )
    assert (
        info["admission"]["frames_modified"]
        == rep["admission"]["frames_modified"]
        == [T - 2, T - 1]
    )
    assert info["lineage"]["n_split_chosen"] == rep["lineage"]["n_split_chosen"] > 0
    assert info["lineage"]["params_key"] == "a33373fa51cb"
    assert info["output"]["n_parent_links"] == rep["output"]["n_parent_links"] > 0
    assert (
        info["output"]["n_dividing_parents"] == rep["output"]["n_dividing_parents"] > 0
    )
    assert rep["res_validate"]["fatal"] == {} and not [
        p for p in info["validate"] if p.startswith("FATAL")
    ]
    json.dumps(info)  # the report holds no arrays


def test_without_a_bundle_the_output_is_the_plain_df(case):
    labels, rows, info = objects_and_lineage(
        case["trk"], case["rows"], case["det"], case["raw"], verbose=False
    )
    df, df_rows = ob.plain_df(case["trk"], case["det"])
    assert (
        info["mode"] == "plain_df" and "admission" not in info and "lineage" not in info
    )
    assert np.array_equal(labels, df) and np.array_equal(rows, df_rows)
    assert (rows[:, 3] == 0).all()
    # = the hybrid with an event-free lineage, up to the label numbers
    from cellsam3.video.lineage.p5_stats import Lineage, stats_from_labels

    term, _r, _c = ob.admit_terminal(
        case["trk"], case["rows"], case["det"], case["raw"]
    )
    hyb, hrows = ob.build_hybrid(
        case["trk"], case["det"], df, term, Lineage(stats_from_labels(term)[0])
    )
    assert ob.same_partition(hyb.astype(np.int64), df.astype(np.int64))
    assert len(hrows) == len(rows) and (hrows[:, 3] == 0).all()


def test_pipeline_refuses_a_bundle_of_other_candidate_parameters(case, tmp_path):
    cfg = json.loads(json.dumps(case["cfg"]))
    cfg["cand"]["K"] = 7
    with pytest.raises(ValueError, match="params_key"):
        objects_and_lineage(
            case["trk"],
            case["rows"],
            case["det"],
            case["raw"],
            bundle=case["ckpt"],
            lineage_cfg=cfg,
            verbose=False,
        )
    with pytest.raises(ValueError, match="kind"):
        objects_and_lineage(
            case["trk"],
            case["rows"],
            case["det"],
            case["raw"],
            bundle=case["ckpt"],
            lineage_cfg={**cfg, "kind": "other"},
            verbose=False,
        )


# ------------------------------------------------------------------ through track_video ------
def test_track_video_runs_the_object_stages(tmp_path):
    pytest.importorskip("torch")
    from test_v6_detections import CFG, DetDemo
    import test_tracking_fakes as fk

    from cellsam3.video import TrackingConfig, track_video, write_ctc

    frames = np.stack(fk.blob_frames(12, divide_at=6))
    cfg = TrackingConfig(**CFG)
    lc = load_config()
    bundle = make_random_bundle(tmp_path / "b.pt", lc["cand"], seed=1)
    assert bundle["params_key"] == "a33373fa51cb"
    trk_only = track_video(DetDemo(), frames, config=cfg, objects=False, verbose=False)
    assert trk_only.report["objects"] == {"mode": "skipped", "why": "objects=False"}
    for lineage, mode in ((None, "plain_df"), (str(tmp_path / "b.pt"), "hybrid")):
        for df_no_det in (False, True):
            r = track_video(
                DetDemo(),
                frames,
                config=cfg,
                lineage=lineage,
                df_no_det=df_no_det,
                verbose=False,
            )
            o = r.report["objects"]
            assert o["mode"] == mode and o["df_no_det"] is df_no_det
            assert o["detections"]["n_windows"] >= 1
            assert r.labels.dtype == np.int32 and r.labels.shape == frames.shape
            assert not [
                p for p in ob.validate_ctc(r.labels, r.rows) if p.startswith("FATAL")
            ]
            if (
                df_no_det and mode == "plain_df"
            ):  # DF on zero DET maps: the TRK partition
                assert ob.same_partition(
                    r.labels.astype(np.int64), trk_only.labels.astype(np.int64)
                )
            if mode == "hybrid":
                assert o["lineage"]["n_members"] == 15 and "admission" in o
            json.dumps(r.report, default=str)
            write_ctc(r, tmp_path / f"RES_{mode}_{df_no_det}")
    # the object step needs the detections
    with pytest.raises(ValueError, match="save_detections"):
        track_video(
            DetDemo(),
            frames,
            config=TrackingConfig(**CFG, save_detections=False),
            verbose=False,
        )
