"""Track a CTC-format image sequence and write a CTC RES folder.

    python -m cellsam3.video.run --input DATA/Fluo-N2DL-HeLa/01 --output DATA/Fluo-N2DL-HeLa/01_RES \
        --weights detector.pt --backbone-ckpt backbone.pt --tracker-ckpt sam3.1_multiplex.pt \
        [--lineage-ckpt lineage.pt]

`--dataset` selects the per-dataset preset (diameter, object pool, chunking) of the 2D Cell
Tracking Challenge sets; for any other data pass `--diameter` (and `--prompt`). Requires SAM 3
(`sam3`) and a CUDA GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from cellsam3.video.config import PRESETS, LineageConfig, TrackingConfig, Weights, preset


def track(
    input_dir,
    output_dir,
    weights: Weights,
    config: TrackingConfig,
    lineage: LineageConfig | None = None,
    *,
    dataset: str | None = None,
    demo=None,
    work_dir=None,
    verbose: bool = True,
) -> dict:
    """Track `input_dir` (a folder of `t*.tif` frames) and write the RES folder `output_dir`.

    `weights.lineage` set -> parent links are added after tracking; unset -> every track has
    parent 0. `demo` is an already-built model (see `cellsam3.video.model.build_model`); it is built
    from `weights` when omitted. Intermediate files go to `work_dir` (a temporary folder by
    default). Returns the run report.
    """
    from cellsam3.video.sequence import prepare_model, run_sequence

    config.validate()
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    t0 = time.time()
    if demo is None:
        from cellsam3.video.model import build_model

        demo = build_model(weights, max_num_objects=config.max_num_objects)
    prepare_model(demo, config)

    own_tmp = None
    if work_dir is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="tracking_")
        work_dir = own_tmp.name
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        tracker_res = work_dir / "tracker_res"
        report = run_sequence(
            demo, input_dir, tracker_res, config, dataset_name=dataset, verbose=verbose
        )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        if weights.lineage:
            from cellsam3.video.lineage import add_parent_links

            report["lineage"] = add_parent_links(
                tracker_res,
                input_dir,
                Path(weights.lineage),
                output_dir,
                lineage or LineageConfig(),
                verbose=verbose,
                limit_frames=config.limit_frames,
            )
        else:
            if output_dir.exists():
                shutil.rmtree(output_dir)
            shutil.move(str(tracker_res), str(output_dir))
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()
    n_masks = len(list(output_dir.glob("mask*.tif")))
    report["output"] = {"dir": str(output_dir), "masks": n_masks}
    report["seconds"]["total"] = round(time.time() - t0, 1)
    if verbose:
        print(f"RES -> {output_dir} ({n_masks} masks)", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Track a CTC image sequence and write a CTC RES folder."
    )
    ap.add_argument(
        "--input", required=True, help="sequence folder with the t*.tif frames"
    )
    ap.add_argument("--output", required=True, help="RES folder to write")
    g = ap.add_argument_group("weights")
    g.add_argument("--weights", required=True, help="detector checkpoint")
    g.add_argument("--backbone-ckpt", required=True, help="cell backbone checkpoint")
    g.add_argument(
        "--tracker-ckpt", required=True, help="SAM 3.1 multiplex tracker checkpoint"
    )
    g.add_argument(
        "--lineage-ckpt",
        default=None,
        help="lineage scorer checkpoint; enables parent links",
    )
    g.add_argument(
        "--lineage-bias",
        type=float,
        default=LineageConfig.bias,
        help="decode bias for the lineage scorer (default %(default)s)",
    )
    g = ap.add_argument_group("dataset")
    g.add_argument(
        "--dataset",
        default=None,
        help=f"CTC dataset name; selects a preset. One of {', '.join(PRESETS)}. "
        "Default: the name of the input folder's parent, if it is one of these",
    )
    g.add_argument(
        "--diameter",
        type=float,
        default=None,
        help="median cell diameter in native pixels (overrides the preset)",
    )
    g.add_argument(
        "--max-num-objects", type=int, default=None, help="tracker object pool"
    )
    g.add_argument(
        "--chunk-frames",
        type=int,
        default=None,
        help="re-initialise the tracker every N frames in every window",
    )
    g.add_argument(
        "--chunk-when-capped",
        type=int,
        default=None,
        help="re-track a window in chunks of N frames when its object pool filled",
    )
    g.add_argument(
        "--capped-pool", type=int, default=None, help="object pool for that re-track"
    )
    g.add_argument(
        "--prompt",
        choices=["wholecell", "nuclear"],
        default=None,
        help="text prompt; derived from a CTC dataset name by default",
    )
    g = ap.add_argument_group("run")
    g.add_argument(
        "--limit-frames",
        type=int,
        default=None,
        help="debug: track only the first N frames",
    )
    g.add_argument(
        "--max-gpu-gib",
        type=float,
        default=None,
        help="override the GPU memory guard (0 = 95%% of device 0)",
    )
    g.add_argument("--work-dir", default=None, help="folder for intermediate files")
    g.add_argument("--report", default=None, help="write the run report (JSON) here")
    return ap


def config_from_args(a: argparse.Namespace) -> tuple[TrackingConfig, str | None]:
    """The effective config and dataset name for parsed CLI arguments."""
    dataset = a.dataset or Path(a.input).resolve().parent.name
    base = preset(dataset) if dataset in PRESETS else TrackingConfig()
    if dataset in PRESETS:
        print(f"preset: {dataset}", flush=True)
    kw = dict(
        diameter=a.diameter,
        max_num_objects=a.max_num_objects,
        chunk_frames=a.chunk_frames,
        chunk_when_capped=a.chunk_when_capped,
        capped_pool=a.capped_pool,
        prompt=a.prompt,
        limit_frames=a.limit_frames,
        max_gpu_gib=a.max_gpu_gib,
    )
    # asking for chunk_frames replaces the preset's capped-window re-track, and vice versa
    if a.chunk_frames and a.chunk_when_capped is None:
        kw["chunk_when_capped"] = 0
    if a.chunk_when_capped and a.chunk_frames is None:
        kw["chunk_frames"] = 0
    cfg = base.with_overrides(**kw)
    cfg.validate()
    return cfg, dataset


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cfg, dataset = config_from_args(a)
    # expandable segments avoid allocator fragmentation across the many windows of a sequence
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    weights = Weights(
        detector=a.weights,
        backbone=a.backbone_ckpt,
        tracker=a.tracker_ckpt,
        lineage=a.lineage_ckpt,
    )
    report = track(
        a.input,
        a.output,
        weights,
        cfg,
        LineageConfig(bias=a.lineage_bias),
        dataset=dataset,
        work_dir=a.work_dir,
    )
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        with open(a.report, "w") as f:
            json.dump(
                {"config": asdict(cfg), "report": report}, f, indent=2, default=str
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
