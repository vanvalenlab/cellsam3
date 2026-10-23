"""Track a CTC-format image sequence and write a CTC RES folder.

    python -m cellsam3.video.run --input DATA/Fluo-N2DL-HeLa/01 --output DATA/Fluo-N2DL-HeLa/01_RES \
        --weights detector.pt --backbone-ckpt backbone.pt --tracker-ckpt sam3.1_multiplex.pt \
        [--lineage-ckpt lineage.pt]

`--dataset` selects the per-dataset preset (diameter, object pool, chunking) of the 2D Cell
Tracking Challenge sets; for any other data pass `--prompt`, and the diameter is estimated from
the frames unless `--diameter` gives it (`--diameter auto` equals omitting it). Requires SAM 3
(`sam3`) and a CUDA GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from cellsam3.video.config import (
    PRESETS,
    LineageConfig,
    TrackingConfig,
    Weights,
    preset,
)


class _RawFrames:
    """The raw frame files, read on demand (the lineage step reads each frame once)."""

    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, t):
        from cellsam3.video.frames import read_raw

        return read_raw(self.files[t])


def track(
    input_dir,
    output_dir,
    weights: Weights,
    config: TrackingConfig,
    lineage: LineageConfig | None = None,
    *,
    dataset: str | None = None,
    demo=None,
    verbose: bool = True,
) -> dict:
    """Track `input_dir` (a folder of `t*.tif` frames) and write the RES folder `output_dir`.

    The folder front end of `cellsam3.video.track_video`: frames are read from the files,
    tracked in memory and written with `write_ctc`, the mask numbers padded like the input
    names. `weights.lineage` set -> parent links are added after tracking; unset -> every
    track has parent 0. `demo` is an already-built model (see
    `cellsam3.video.model.build_model`); it is built from `weights` when omitted. The prompt is
    `config.prompt`, else the one implied by `dataset` (default: the name of the input folder's
    parent). `config.diameter == 0` -> the diameter is estimated from the frames as in
    `track_video`, and recorded in `report["scale"]`. Returns the run report.
    """
    from cellsam3.video.api import _fill_diameter, _track, write_ctc
    from cellsam3.video.config import prompt_for
    from cellsam3.video.frames import (
        frame_number,
        list_frames,
        preprocess_grays,
        read_gray01,
    )

    config.validate()
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    t0 = time.time()
    if demo is None:
        from cellsam3.video.model import build_model

        demo = build_model(weights, max_num_objects=config.max_num_objects)
    files = list_frames(input_dir)
    track_files = files[: config.limit_frames] if config.limit_frames else files
    if not track_files:
        raise FileNotFoundError(f"no .tif frames in {input_dir}")
    prepared = preprocess_grays([read_gray01(f) for f in track_files])
    prompt = config.prompt or prompt_for(dataset or input_dir.resolve().parent.name)
    # the lineage step reads the raw files in frame-number order
    raw = sorted(files, key=frame_number)
    raw = _RawFrames(raw[: config.limit_frames] if config.limit_frames else raw)

    config, est = _fill_diameter(demo, prepared, config, prompt, verbose)
    result = _track(
        demo, prepared, raw, config, prompt, weights.lineage, lineage, verbose
    )
    digits = max(3, len(track_files[0].stem) - 1)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    write_ctc(result, output_dir, digits=digits)
    report = result.report
    if est is not None:
        report["scale"] = est.to_dict()
    report["digits"] = digits
    report["output"] = {"dir": str(output_dir), "masks": result.n_frames}
    report["seconds"]["total"] = round(time.time() - t0, 1)
    if verbose:
        print(f"RES -> {output_dir} ({result.n_frames} masks)", flush=True)
    return report


def diameter_arg(text: str) -> float:
    """`--diameter` value: a number of native pixels, or `auto` (= 0.0, estimate it).

    `auto` is 0.0 rather than None so that it also overrides a preset's diameter; an omitted
    flag stays None and leaves the preset's (or the default 0.0, i.e. estimate) in place.
    """
    if text.strip().lower() == "auto":
        return 0.0
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number of pixels or 'auto', got {text!r}"
        ) from None


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog, description="Track a CTC image sequence and write a CTC RES folder."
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
        type=diameter_arg,
        default=None,
        help="median cell diameter in native pixels (overrides the preset), or 'auto' to "
        "estimate it from the frames; omitted = the preset's, else estimated",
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
        help="GPU memory budget in GiB that the run is fitted to: pool, offload, chunking "
        "(0 = 95%% of device 0); with auto_fit off, a run predicted above it is refused",
    )
    g.add_argument(
        "--work-dir",
        default=None,
        help="unused (tracking keeps no intermediate files); accepted for old command lines",
    )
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


def main(argv=None, prog: str | None = None) -> int:
    a = build_parser(prog).parse_args(argv)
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
    )
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        with open(a.report, "w") as f:
            # config.user_set is a frozenset: written as a sorted list, so reports diff cleanly
            json.dump(
                {"config": asdict(cfg), "report": report},
                f,
                indent=2,
                default=lambda o: sorted(o) if isinstance(o, frozenset) else str(o),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
