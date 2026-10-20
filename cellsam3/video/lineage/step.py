"""Parent-link step: add division parents to a tracked label volume.

The tracker output has no lineage (parent 0 on every track). This step builds candidate
divisions from the labels and the raw images, scores them with a trained scorer, decodes a
legal set of divisions, and relabels the volume. Mask pixels never move: a mother track that
continues past her division frame is cut there, and the continuation becomes one of the
daughters.
"""

from __future__ import annotations

from pathlib import Path

from cellsam3.video.config import LineageConfig
from cellsam3.video.lineage.candidates import FrameRows, build_groups, params_key
from cellsam3.video.lineage.decode import decode_sequence
from cellsam3.video.lineage.frontier import Lineage, emit, load_stats
from cellsam3.video.lineage.scorer import cand_params_key, load_checkpoint, predict


def add_parent_links(
    labels,
    raw_frames,
    ckpt_path: Path,
    cfg: LineageConfig | None = None,
    verbose: bool = True,
):
    """Parent links for a tracked volume -> `(labels, rows, info)`.

    `labels` is the `(T, H, W)` tracker output (contiguous tracks); it is relabelled in place.
    `raw_frames` are the T raw images (the node features use image intensity). `rows` is the
    `(N, 4)` track table `(label, first, last, parent)`; `info` is the decode report.
    """
    cfg = cfg or LineageConfig()
    ckpt = load_checkpoint(ckpt_path)
    want, have = params_key(cfg.cand), cand_params_key(ckpt["config"])
    if want != have:
        raise ValueError(
            f"candidate parameters do not match the checkpoint's "
            f"(key {want} vs {have}); pass the LineageConfig it was trained with"
        )

    stats, n_frames = load_stats(labels)
    c = build_groups(
        Lineage(stats), stats, n_frames, FrameRows(labels, raw_frames), dict(cfg.cand)
    )
    logits = predict(ckpt, c)
    lin, chosen, info = decode_sequence(
        c, logits, stats, cfg.bias, cfg.min_cycle, cfg.solver, cfg.time_limit
    )
    labels, rows = emit(labels, lin)
    if verbose:
        print(
            f"  lineage: {len(c['group_meta'])} groups, {len(c['pair_group'])} candidate "
            f"pairs, {len(chosen)} divisions chosen ({info['solver']})",
            flush=True,
        )
    return labels, rows, {
        "groups": int(len(c["group_meta"])),
        "pairs": int(len(c["pair_group"])),
        "events": len(chosen),
        "n_frames": n_frames,
        **{k: v for k, v in info.items() if not isinstance(v, (list, dict))},
    }
