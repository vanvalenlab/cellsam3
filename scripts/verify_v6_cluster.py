"""Helper of `scripts/verify_v6_cluster.sh`: compare the deploy package with the v6 package run.

Three subcommands (all paths are arguments; the shell script holds the cluster paths):

  compare A B
      Compare a pair of CTC RES folders. Require identical file sets (ignoring
      `_provenance.json`), identical decoded mask dtypes, shapes and pixels, and identical
      `res_track.txt` bytes. Report raw byte matches separately. Exit 0 on a match, else 1.

  track --input SEQ --output DIR <the flags of `cellsam3 track`>
      GPU. Runs only the tracker of the deploy package (stage 1, with the detections recorded),
      as `cellsam3 track` runs it, and writes DIR/tracker_RES (the tracker labels, CTC) and
      DIR/<DS>__<SEQ>.npz (the shard file in the reference schema, `detections.write_shard_npz`).

  stages --img SEQ --tracker-res TRK --shard NPZ --bundle B --out DIR [--v6-work W]
         [--v6-res PKG] [--v6-tracker V6TRK] [--v6-report J] [--df-no-det]
      CPU. Runs stages 2-4 of the deploy package on a tracker RES + shard (ours or the v6
      run's) and compares every stage with the v6 intermediates where they are given:
      TRK vs V6TRK, the DET maps vs W/det, the term stack vs W/term, the plain DF vs W/df, the
      lineage counts vs the l141 report J, the decoded output masks and track file vs PKG
      after writing them to DIR/RES. Exit 0 when every given comparison is equal.

The raw frames are the `t*.tif` files of SEQ read as float32 (`frames.read_gray_raw`), in
frame-number order, as the reference reads them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SIDECARS = ("_provenance.json",)


# ------------------------------------------------------------------ RES folders ---------------
def _masks(d: Path) -> list[Path]:
    from cellsam3.video.frames import frame_number

    return sorted(Path(d).glob("mask*.tif"), key=frame_number)


def read_res(d: Path):
    """`(labels (T, H, W) with the files' dtype, rows (N, 4) int64)` of a CTC folder."""
    import tifffile

    ps = _masks(d)
    if not ps:
        raise SystemExit(f"no mask*.tif in {d}")
    vol = np.stack([tifffile.imread(str(p)) for p in ps])
    rows = []
    tr = Path(d) / "res_track.txt"
    if tr.exists():
        rows = [
            [int(x) for x in ln.split()]
            for ln in tr.read_text().splitlines()
            if ln.strip()
        ]
    return vol, np.array(rows, np.int64).reshape(-1, 4)


def _partition_equal(a: np.ndarray, b: np.ndarray) -> bool:
    from cellsam3.video.objects import same_partition

    return bool(same_partition(a.astype(np.int64), b.astype(np.int64)))


def compare_res(a: Path, b: Path, label: str) -> bool:
    """Compare two CTC RES folders (`res_track.txt` bytes + `mask*.tif` dtype/shape/pixels)."""
    import tifffile

    a, b = Path(a), Path(b)
    fa = {p.name for p in a.iterdir() if p.name not in SIDECARS}
    fb = {p.name for p in b.iterdir() if p.name not in SIDECARS}
    only_a, only_b = sorted(fa - fb), sorted(fb - fa)
    byte_same, array_same, diff = 0, 0, []
    for n in sorted(fa & fb):
        if (a / n).read_bytes() == (b / n).read_bytes():
            byte_same += 1
            array_same += 1
            continue
        if n == "res_track.txt":
            diff.append(n)
            continue
        try:
            x, y = tifffile.imread(str(a / n)), tifffile.imread(str(b / n))
        except Exception:
            diff.append(n)
            continue
        if x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y):
            array_same += 1
        else:
            diff.append(n)
    ok = not (only_a or only_b or diff)
    total = len(fa | fb)
    print(
        f"[{label}] {a} vs {b}: {array_same}/{total} files match by mask arrays or track-file bytes "
        f"({byte_same}/{total} raw-byte-identical)"
        + ("" if ok else f"; only in first {only_a[:5]}, only in second {only_b[:5]}")
    )
    for n in diff[:20]:
        if n == "res_track.txt":
            ra = (a / n).read_text().splitlines()
            rb = (b / n).read_text().splitlines()
            pa = sum(1 for r in ra if r.split()[3] != "0")
            pb = sum(1 for r in rb if r.split()[3] != "0")
            print(
                f"    res_track.txt differs: {len(ra)} vs {len(rb)} tracks, "
                f"{pa} vs {pb} parent links, {len(set(ra) ^ set(rb))} lines not in both"
            )
            continue
        x, y = tifffile.imread(str(a / n)), tifffile.imread(str(b / n))
        if x.shape != y.shape:
            print(f"    {n}: shape {x.shape} vs {y.shape}")
            continue
        npx = int((x != y).sum())
        print(
            f"    {n}: {npx} pixels differ ({x.dtype} vs {y.dtype}); same partition: "
            f"{_partition_equal(x, y)}; foreground equal: {bool(np.array_equal(x > 0, y > 0))}"
        )
    if len(diff) > 20:
        print(f"    ... {len(diff) - 20} more files differ")
    return ok


def compare_arrays(name: str, ours: np.ndarray, ref: np.ndarray) -> bool:
    ok = ours.shape == ref.shape and bool(np.array_equal(ours, ref))
    if ok:
        print(f"[{name}] equal ({ours.shape}, ours {ours.dtype}, v6 {ref.dtype})")
        return True
    if ours.shape != ref.shape:
        print(f"[{name}] DIFFER: shape {ours.shape} vs {ref.shape}")
        return False
    bad = [t for t in range(len(ours)) if not np.array_equal(ours[t], ref[t])]
    print(
        f"[{name}] DIFFER on {len(bad)}/{len(ours)} frames, first {bad[:8]}; "
        f"pixels {int((ours != ref).sum())}; same partition on frame {bad[0]}: "
        f"{_partition_equal(ours[bad[0]], ref[bad[0]])}"
    )
    return False


def compare_rows(name: str, ours: np.ndarray, ref: np.ndarray) -> bool:
    ok = bool(np.array_equal(ours, ref))
    print(
        f"[{name} rows] {'equal' if ok else 'DIFFER'}: {len(ours)} vs {len(ref)} tracks, "
        f"{int((ours[:, 3] != 0).sum())} vs {int((ref[:, 3] != 0).sum())} parent links"
    )
    return ok


def _raw(img: Path, T: int) -> np.ndarray:
    from cellsam3.video.frames import frame_number, read_gray_raw

    files = sorted(Path(img).glob("t*.tif"), key=frame_number)
    if len(files) != T:
        raise SystemExit(f"{img}: {len(files)} t*.tif frames vs {T} RES frames")
    return np.stack([read_gray_raw(p) for p in files])


# ------------------------------------------------------------------ subcommands ---------------
def cmd_compare(a) -> int:
    return 0 if compare_res(a.first, a.second, "RES") else 1


def cmd_track(argv) -> int:
    """Stage 1 only, as `cellsam3 track` runs it: tracker labels + the shard file."""
    from cellsam3.video.api import TrackedVideo, _fill_diameter, write_ctc
    from cellsam3.video.config import prompt_for
    from cellsam3.video.detections import write_shard_npz
    from cellsam3.video.frames import list_frames, preprocess_grays, read_gray01
    from cellsam3.video.model import build_model
    from cellsam3.video.run import build_parser, config_from_args, weights_from_args
    from cellsam3.video.sequence import prepare_model, run_sequence

    a = build_parser("verify_v6_cluster.py track").parse_args(argv)
    cfg, dataset = config_from_args(a)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    files = list_frames(a.input)
    if not files:
        raise FileNotFoundError(f"no .tif frames in {a.input}")
    from cellsam3.video.frames import frame_digits
    from cellsam3.video.run import _check_frame_order

    _check_frame_order(files, a.input)
    if cfg.limit_frames:
        files = files[: cfg.limit_frames]
    prompt = cfg.prompt or prompt_for(dataset)
    demo = build_model(weights_from_args(a), max_num_objects=cfg.max_num_objects)
    prepared = preprocess_grays([read_gray01(f) for f in files])
    cfg, _est = _fill_diameter(demo, prepared, cfg, prompt, True)
    prepare_model(demo, cfg)
    cap: dict = {"keep_shards": True}  # write_shard_npz needs the shards
    labels, rows, report = run_sequence(demo, prepared, cfg, prompt, capture=cap)
    digits = frame_digits(files[0])
    write_ctc(
        TrackedVideo(labels=labels, rows=rows), out / "tracker_RES", digits=digits
    )
    seq = Path(a.input).name
    shard = write_shard_npz(
        out / f"{dataset}__{seq}.npz",
        cap["shards"],
        cap["plan"],
        [f.stem for f in files],
        {"prompt": prompt, "save_detections": True},
    )
    (out / "track_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"tracker RES -> {out / 'tracker_RES'}; shard -> {shard}")
    return 0


def cmd_stages(a) -> int:
    from cellsam3.video import objects as ob
    from cellsam3.video.api import TrackedVideo, write_ctc
    from cellsam3.video.detections import detection_maps, load_det_windows
    from cellsam3.video.pipeline import objects_and_lineage

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    oks = []
    if a.v6_tracker:
        oks.append(compare_res(a.tracker_res, a.v6_tracker, "tracker RES"))
    trk, trk_rows = read_res(Path(a.tracker_res))
    T, H, W = trk.shape
    wins, plan, _meta = load_det_windows(a.shard)
    if (int(plan["native_h"]), int(plan["native_w"])) != (H, W):
        raise SystemExit(
            f"shard plan {plan['native_h']}x{plan['native_w']} vs RES {H}x{W}"
        )
    det = detection_maps(wins, H, W, T)
    raw = _raw(Path(a.img), T)
    work = Path(a.v6_work) if a.v6_work else None
    if work is not None and (work / "det").is_dir():
        oks.append(compare_arrays("DET maps", det, read_res(work / "det")[0]))
    term, term_rows, changed = ob.admit_terminal(trk, trk_rows, det, raw)
    print(f"admission: frames changed {changed}")
    if work is not None and (work / "term").is_dir():
        rt, rr = read_res(work / "term")
        oks += [
            compare_arrays("term stack", term, rt),
            compare_rows("term", term_rows, rr),
        ]
    df, df_rows = ob.plain_df(trk, det, df_no_det=a.df_no_det)
    if work is not None and (work / "df").is_dir():
        rd, rr = read_res(work / "df")
        oks += [
            compare_arrays("plain DF", df, rd),
            compare_rows("plain DF", df_rows, rr),
        ]
    labels, rows, info = objects_and_lineage(
        trk,
        trk_rows,
        det,
        raw,
        bundle=a.bundle,
        lineage_cfg=a.lineage_config,
        df_no_det=a.df_no_det,
    )
    (out / "objects_info.json").write_text(json.dumps(info, indent=1, default=str))
    if a.v6_report and Path(a.v6_report).is_file():
        rep = json.loads(Path(a.v6_report).read_text())
        for k in (
            "n_split_chosen",
            "n_clump_chosen",
            "groups",
            "pairs",
            "clumps",
            "merges",
        ):
            v6 = rep.get("lineage", {}).get(k)
            ours = info.get("lineage", {}).get(k)
            print(
                f"[lineage {k}] ours {ours} vs v6 {v6}"
                + ("" if ours == v6 else "  DIFFER")
            )
            oks.append(ours == v6)
        print(
            f"[family] ours {info.get('admission', {}).get('family')} vs v6 {rep.get('family')}"
        )
    digits = max(3, len(_masks(Path(a.tracker_res))[0].stem) - 4)
    res = write_ctc(
        TrackedVideo(labels=labels.astype(np.int32), rows=rows),
        out / "RES",
        digits=digits,
    )
    if a.v6_res:
        rl, rr = read_res(Path(a.v6_res))
        oks += [
            compare_arrays("output", labels, rl),
            compare_rows("output", rows, rr),
            compare_res(res, a.v6_res, "output RES"),
        ]
    ok = all(oks)
    note = "" if oks else " (no reference comparisons requested)"
    print(
        f"STAGES {'EQUAL' if ok else 'DIFFER'} ({sum(oks)}/{len(oks)} comparisons equal){note}"
    )
    return 0 if ok else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "track":
        return cmd_track(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("first", type=Path)
    c.add_argument("second", type=Path)
    s = sub.add_parser("stages")
    s.add_argument("--img", required=True, type=Path)
    s.add_argument("--tracker-res", required=True, type=Path)
    s.add_argument("--shard", required=True, type=Path)
    s.add_argument("--bundle", required=True)
    s.add_argument("--lineage-config", default=None)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--v6-work", default=None)
    s.add_argument("--v6-res", default=None)
    s.add_argument("--v6-tracker", default=None)
    s.add_argument("--v6-report", default=None)
    s.add_argument("--df-no-det", action="store_true")
    sub.add_parser("track", help="see the module docstring")
    a = ap.parse_args(argv)
    return {"compare": cmd_compare, "stages": cmd_stages}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
