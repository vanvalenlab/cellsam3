"""Parent-link step: add division parents to a tracker RES.

The tracker RES has no lineage (parent column 0). This step builds candidate divisions from
the RES masks and the raw images, scores them with a trained scorer, decodes a legal set of
divisions, and writes a new RES. Mask pixels never move: a mother track that continues past
her division frame is cut there, and the continuation becomes one of the daughters.
"""

from __future__ import annotations

from pathlib import Path

from cellsam3.video.config import LineageConfig
from cellsam3.video.lineage.candidates import FrameRows, build_groups, params_key
from cellsam3.video.lineage.decode import decode_sequence
from cellsam3.video.lineage.frontier import Lineage, emit, load_stats
from cellsam3.video.lineage.scorer import cand_params_key, load_checkpoint, predict


def add_parent_links(
    res_dir: Path,
    img_dir: Path,
    ckpt_path: Path,
    out_dir: Path,
    cfg: LineageConfig | None = None,
    verbose: bool = True,
    limit_frames: int | None = None,
) -> dict:
    """Write to `out_dir` the RES of `res_dir` with parent links filled in.

    `img_dir` is the raw sequence (the node features use image intensity). Returns decode info.
    """
    cfg = cfg or LineageConfig()
    ckpt = load_checkpoint(ckpt_path)
    want, have = params_key(cfg.cand), cand_params_key(ckpt["config"])
    if want != have:
        raise ValueError(
            f"candidate parameters do not match the checkpoint's "
            f"(key {want} vs {have}); pass the LineageConfig it was trained with"
        )

    stats, n_frames = load_stats(res_dir)
    c = build_groups(
        Lineage(stats), stats, n_frames, FrameRows(res_dir, img_dir, limit_frames), dict(cfg.cand)
    )
    logits = predict(ckpt, c)
    lin, chosen, info = decode_sequence(
        c, logits, stats, cfg.bias, cfg.min_cycle, cfg.solver, cfg.time_limit
    )
    emit(res_dir, out_dir, lin, n_frames)
    if verbose:
        print(
            f"  lineage: {len(c['group_meta'])} groups, {len(c['pair_group'])} candidate "
            f"pairs, {len(chosen)} divisions chosen ({info['solver']})",
            flush=True,
        )
    return {
        "groups": int(len(c["group_meta"])),
        "pairs": int(len(c["pair_group"])),
        "events": len(chosen),
        "n_frames": n_frames,
        **{k: v for k, v in info.items() if not isinstance(v, (list, dict))},
    }
