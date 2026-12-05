"""Track a CTC-format image sequence and write a CTC RES folder.

    python -m cellsam3.video.run --input DATA/Fluo-N2DL-HeLa/01 --output DATA/Fluo-N2DL-HeLa/01_RES \
        [--weights video] [--lineage-ckpt lineage] [--no-objects] [--df-no-det]

The run has the four stages of `cellsam3.video.track_video`: tracking (with the detections
recorded), objects (detection maps, terminal-frame admission, plain detection fusion), the division
lineage (with `--lineage-ckpt`) and the hybrid output. `--no-objects` writes the tracker labels
only; without `--lineage-ckpt` the output is the plain DF objects, every parent 0.
`--df-no-det` fuses with all-zero detection maps; it is on by default without a preset and for
the BF-C2DL-HSC and BF-C2DL-MuSC presets, and `--no-df-no-det` turns it off. When the object step
fails, the run prints a warning, writes the tracker labels and exits 0; the report records
`objects.mode = "failed"` with the stage and the error (`--strict-objects` stops with the error
instead). `--backbone-ckpt` is optional: the strict load of `--weights` overwrites it.

`--dataset` selects the per-dataset preset (diameter, object pool, chunking) of the 2D Cell
Tracking Challenge sets; for any other data pass `--prompt`, and the diameter is estimated from
the frames unless `--diameter` gives it (`--diameter auto` forces an estimate even over a
preset diameter). Requires SAM 3 (`sam3`) and a CUDA GPU.

`track_movie` / `main_movie` (`cellsam3 track-movie`) do the same for one TIFF or `.npy` movie
file, and also write a label stack and, on request, an overlay movie. Both commands build their
flags from the same `add_weight_args`, `add_config_args`, `add_points_args` and `add_run_args`;
`--points FILE.csv` tracks only the clicked cells, and `--points FILE.csv --detect` also tracks
the cells that the text prompt finds, with the clicked cells added to them (see `track_video`).
The click-point runs skip the object stages and the lineage.

Run as a script (`python -m cellsam3.video.run`), this module sets `MKL_CBWR=AVX2,STRICT` and
`DNNL_MAX_CPU_ISA=AVX2` (unless set) before numpy and torch load, as `cellsam3` does
(`cellsam3.cli`): the CPU settings that make the lineage step give the same numbers on
different CPUs.
"""

from __future__ import annotations

import os
import platform

if __name__ == "__main__" and platform.machine() in ("x86_64", "AMD64"):
    # before numpy / torch initialise MKL and oneDNN (see the module docstring)
    os.environ.setdefault("MKL_CBWR", "AVX2,STRICT")
    os.environ.setdefault("DNNL_MAX_CPU_ISA", "AVX2")

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from cellsam3.video.config import (
    PRESETS,
    TrackingConfig,
    Weights,
    preset,
)


class _RawFrames:
    """The raw frame files, read on demand as float32 raw intensity (`frames.read_gray_raw`);
    the object step reads each frame once."""

    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, t):
        from cellsam3.video.frames import read_gray_raw

        return read_gray_raw(self.files[t])


def _check_frame_order(files, input_dir) -> None:
    """Refuse a folder whose name order is not its frame-number order (e.g. unpadded names
    `t1, t2, t10`).

    The tracker reads the frames in name order and the object step reads the same list; the
    tracker reads its images in frame-number order and refuses a sequence whose image
    numbers differ from those of the tracker's RES. The two orders are equal only when the
    names sort by their numbers, so any other folder raises `ValueError`.
    """
    from cellsam3.video.frames import frame_number

    nums = [frame_number(f) for f in files]
    if nums != sorted(nums) or len(set(nums)) != len(nums):
        bad = next(
            (i for i in range(1, len(nums)) if nums[i] <= nums[i - 1]), len(nums) - 1
        )
        raise ValueError(
            f"{input_dir}: the frame files in name order do not have increasing frame "
            f"numbers ({files[bad - 1].name} before {files[bad].name}); zero-pad the "
            "numbers (t000.tif, t001.tif, ...) so that the name order is the time order"
        )


def track(
    input_dir,
    output_dir,
    weights: Weights,
    config: TrackingConfig,
    lineage_config=None,
    *,
    dataset: str | None = None,
    demo=None,
    verbose: bool = True,
    points=None,
    detect: bool = False,
    objects: bool = True,
    df_no_det: bool | None = None,
    strict_objects: bool = False,
) -> dict:
    """Track `input_dir` (a folder of `t*.tif` frames) and write the RES folder `output_dir`.

    The folder front end of `cellsam3.video.track_video`: frames are read from the files,
    tracked in memory and written with `write_ctc`, the mask numbers padded like the input
    names. `objects`, `strict_objects` and `lineage_config` are those of `track_video`; the division
    lineage bundle is `weights.lineage` (unset -> no lineage: plain DF objects, every parent 0).
    `df_no_det=None` takes the setting of the dataset (`config.df_no_det_for`: False for the
    presets other than BF-C2DL-HSC and BF-C2DL-MuSC, True for those two and for a name that is
    not a preset); an explicit True or False wins. An error in the object
    stages writes the tracker labels, with `report["objects"]["mode"] == "failed"` (see
    `track_video`), unless `strict_objects`.
    The tracker and the object stages read the same `t*.tif` files, in name order (the object
    stages as float32 raw intensity, `frames.read_gray_raw`); a folder whose name order is not
    its frame-number order (unpadded names such as `t1, t2, t10`) raises `ValueError`. `demo` is an already-built model (see
    `cellsam3.video.model.build_model`); it is built from `weights` when omitted. The prompt is
    `config.prompt`, else the one implied by `dataset` (default: the name of the input folder's
    parent). `config.diameter == 0` -> the diameter is estimated from the frames as in
    `track_video`, and recorded in `report["scale"]`. `points` are clicks as in `track_video`:
    only the clicked cells are tracked, and the prompt is needed (and derived) only when the
    diameter is estimated. `detect=True` adds the clicked cells to the text-prompt result; it
    needs `points` and the prompt. Returns the run report.
    """
    from cellsam3.video.api import (
        _check_objects,
        _check_output_dir,
        _fill_diameter,
        _track,
        _validate_lineage_inputs,
        write_ctc,
    )
    from cellsam3.video.config import df_no_det_for, prompt_for
    from cellsam3.video.frames import (
        frame_digits,
        list_frames,
        preprocess_grays,
        read_gray01,
    )
    from cellsam3.video.prompts import validate_points

    config.validate()
    if detect and points is None:
        raise ValueError("detect=True needs points")
    _check_objects(config, objects, points)
    loaded_bundle = None
    if bool(objects) and points is None:
        loaded_bundle, lineage_config = _validate_lineage_inputs(
            weights.lineage, lineage_config
        )
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    source, target = input_dir.resolve(), output_dir.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Input and output directories must be separate")
    _check_output_dir(output_dir)
    df_no_det = df_no_det_for(dataset or input_dir.resolve().parent.name, df_no_det)
    t0 = time.time()
    files = list_frames(input_dir)  # name order, as the tracker reads them
    if not files:
        raise FileNotFoundError(f"no .tif frames in {input_dir}")
    _check_frame_order(files, input_dir)
    track_files = files[: config.limit_frames] if config.limit_frames else files
    if points is not None:
        # a bad click fails before the slow model build; one frame gives the shape
        points = validate_points(
            points, len(track_files), read_gray01(track_files[0]).shape[:2]
        )
    prompt = config.prompt
    if prompt is None and (points is None or detect or config.diameter <= 0):
        # before the slow model build: a name that implies no prompt fails at once
        prompt = prompt_for(dataset or input_dir.resolve().parent.name)
    # the model is built before the frames are read: the prepared frames of a large movie
    # must not sit in host memory during the build
    if demo is None:
        from cellsam3.video.model import build_model

        demo = build_model(weights, max_num_objects=config.max_num_objects)
    prepared = preprocess_grays([read_gray01(f) for f in track_files])
    # the object step reads the same files, in the same order
    raw = _RawFrames(track_files)

    config, est = _fill_diameter(demo, prepared, config, prompt, verbose)
    est_objects = (
        float(est.max_per_window)
        if (est is not None and est.max_per_window > 0)
        else None
    )
    lineage_ckpt = (
        weights.lineage
        if weights.lineage is not None
        else getattr(demo, "lineage_ckpt", None)
    )
    if (
        bool(objects)
        and points is None
        and loaded_bundle is None
        and lineage_ckpt is not None
        and lineage_ckpt != ""
    ):
        loaded_bundle, lineage_config = _validate_lineage_inputs(
            lineage_ckpt, lineage_config
        )
    result = _track(
        demo,
        prepared,
        raw,
        config,
        prompt,
        lineage_ckpt,
        lineage_config,
        verbose,
        points,
        detect,
        objects=objects,
        df_no_det=df_no_det,
        strict_objects=strict_objects,
        loaded_bundle=loaded_bundle,
        objects_per_window=est_objects,
    )
    digits = frame_digits(track_files[0])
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


def track_movie(
    movie_path,
    out_dir,
    weights: Weights,
    config: TrackingConfig,
    lineage_config=None,
    *,
    channel: int | None = None,
    time_axis: str | None = None,
    overlay: bool = False,
    fps: int = 8,
    demo=None,
    verbose: bool = True,
    points=None,
    detect: bool = False,
    objects: bool = True,
    df_no_det: bool | None = None,
    strict_objects: bool = False,
) -> dict:
    """Track one movie file and write everything a user looks at into `out_dir`.

    The file front end of `cellsam3.video.track_video`: `cellsam3.read_movie(movie_path,
    channel, time_axis)` gives the `(T, H, W)` frames, which are tracked with `config` (its
    `prompt` is required: a movie has no CTC dataset name to imply one; diameter 0 =
    estimated). Writes `out_dir/RES/` (CTC masks and `res_track.txt`), `out_dir/labels.tif`
    (the `(T, H, W)` int32 stack), `out_dir/report.json` and, with `overlay`,
    `out_dir/overlay.mp4` (`.gif` without `imageio[ffmpeg]`). The arguments are checked and
    the movie is read before the model is built, so a bad `fps` or a missing channel fails at
    once, not after the tracking. `report.json` is written before the overlay (and again after
    it), so an overlay that fails, e.g. for a missing encoder, never loses the report of a
    finished run. `demo` is an already-built model, built from `weights` when omitted.
    `points` are clicks as in `track_video`: only the clicked cells are tracked, the prompt is
    required only when the diameter is estimated, and the clicks are checked against the movie
    before the model is built. `detect=True` adds the clicked cells to the text-prompt result;
    it needs `points` and the prompt. `objects`, `df_no_det`, `strict_objects` and
    `lineage_config` are those of `track_video`, with the lineage bundle `weights.lineage` (a movie
    has no preset, so `df_no_det=None` is True); the object stages read the movie's frames as
    float32. Returns the run report.
    """
    from cellsam3.io import read_movie
    from cellsam3.video.api import (
        _check_objects,
        _check_output_dir,
        _validate_lineage_inputs,
        _stage_output_dir,
        track_video,
        write_ctc,
    )
    from cellsam3.video.overlay import write_labels_tif, write_overlay
    from cellsam3.video.prompts import validate_points

    config.validate()
    if detect and points is None:
        raise ValueError("detect=True needs points")
    if config.prompt is None and (points is None or detect or config.diameter <= 0):
        raise ValueError(
            "config.prompt ('wholecell' or 'nuclear') is required for a movie"
            + ("" if points is None or detect else " when the diameter is estimated")
        )
    if not fps > 0:
        raise ValueError(f"fps must be > 0, got {fps!r}")
    _check_objects(config, objects, points)
    if bool(objects) and points is None:
        _validate_lineage_inputs(weights.lineage, lineage_config)
    out_dir = Path(out_dir)
    _check_output_dir(out_dir)
    t0 = time.time()
    frames = read_movie(
        movie_path, channel=channel, time_axis=time_axis, verbose=verbose
    )
    if points is not None:
        n = min(len(frames), config.limit_frames or len(frames))
        points = validate_points(points, n, frames.shape[1:3])
    if demo is None:
        from cellsam3.video.model import build_model

        demo = build_model(weights, max_num_objects=config.max_num_objects)
    result = track_video(
        demo,
        frames,
        config=config,
        text_prompt=config.prompt,
        lineage=weights.lineage,
        lineage_config=lineage_config,
        objects=objects,
        df_no_det=df_no_det,
        strict_objects=strict_objects,
        points=points,
        detect=detect,
        verbose=verbose,
    )
    report = result.report
    report["movie"] = {
        "path": str(movie_path),
        "channel": channel,
        "time_axis": time_axis,
        "shape": list(frames.shape),
        "dtype": str(frames.dtype),
    }
    output = {
        "dir": str(out_dir),
        "res": str(out_dir / "RES"),
        "labels": str(out_dir / "labels.tif"),
        "masks": result.n_frames,
    }
    report["output"] = output

    def save_report(folder):
        report["seconds"]["total"] = round(time.time() - t0, 1)
        with open(folder / "report.json", "w") as f:
            json.dump(report, f, indent=2, default=str)

    with _stage_output_dir(out_dir) as staged:
        write_ctc(result, staged / "RES")
        write_labels_tif(result, staged / "labels.tif")
        save_report(staged)
    if overlay:
        output["overlay"] = str(
            write_overlay(frames, result, out_dir / "overlay.mp4", fps=fps)
        )
        save_report(out_dir)
    if verbose:
        print(f"RES, labels.tif, report.json -> {out_dir}", flush=True)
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


def add_weight_args(g, objects_group=None) -> None:
    """The checkpoint flags and (in `objects_group`, default `g`) the object-step flags,
    shared by `cellsam3 track` and `cellsam3 track-movie`."""
    g.add_argument(
        "--weights",
        default="video",
        help="assembled video checkpoint (default: 'video' -> cellsam3_video.pt on "
        "vanvalenlab/cellsam3, or local path such as cellsam3_video.pt)",
    )
    g.add_argument(
        "--tracker-ckpt",
        default=None,
        help="optional stock SAM 3.1 multiplex tracker checkpoint (needed only when --weights "
        "is a bare image-format detector)",
    )
    g.add_argument(
        "--backbone-ckpt",
        default=None,
        help="optional image-format checkpoint overlaid first; the strict load of --weights "
        "overwrites it, so it only sets the query count (default: from --weights)",
    )
    g.add_argument(
        "--lineage-ckpt",
        default=None,
        help="division lineage bundle ('lineage' -> cellsam3_lineage.pt, or local .pt path); "
        "enables parent links",
    )
    g = g if objects_group is None else objects_group
    g.add_argument(
        "--lineage-config",
        default=None,
        help="lineage config JSON (default: the packaged lineage.json)",
    )
    g.add_argument(
        "--no-objects",
        dest="objects",
        action="store_false",
        help="write the tracker labels only: no detection fusion, no lineage",
    )
    g.add_argument(
        "--df-no-det",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fuse with all-zero detection maps: no detection-only objects in the output. "
        "Default: off for the CTC presets other than BF-C2DL-HSC and BF-C2DL-MuSC, on "
        "otherwise (also without a preset); --no-df-no-det turns it off",
    )
    g.add_argument(
        "--strict-objects",
        action="store_true",
        help="stop with the error when the object step fails; by default a warning is "
        "printed, the tracker labels are written and the report records the failure",
    )


def add_config_args(g, prompt_default: str | None = None, advanced=None) -> None:
    """The `TrackingConfig` flags (read by `config_overrides`), shared by both commands.

    `prompt_default` None = the prompt follows from the CTC dataset name (`track`); a movie has
    no dataset name, so `track-movie` passes "wholecell". `--diameter` and `--prompt` go to
    `g`; the pool, batch, window and chunk flags go to `advanced` (default `g`): the GPU fitter
    sets them, and most runs do not need them.
    """
    g.add_argument(
        "--diameter",
        type=diameter_arg,
        default=None,
        help="median cell diameter in native pixels (overrides the preset), or 'auto' to "
        "estimate it from the frames; omitted = the preset's, else estimated",
    )
    g.add_argument(
        "--prompt",
        choices=["wholecell", "nuclear"],
        default=prompt_default,
        help="text prompt; derived from a CTC dataset name by default"
        if prompt_default is None
        else "text prompt (default %(default)s)",
    )
    g = g if advanced is None else advanced
    g.add_argument(
        "--max-num-objects", type=int, default=None, help="tracker object pool"
    )
    g.add_argument(
        "--preserve-conditioning",
        action="store_true",
        default=None,
        help="preserve a surviving cell's tracking memory when a shared anchor is removed",
    )
    g.add_argument(
        "--frame-batch-size",
        type=int,
        help="frames per detector and mask postprocessing batch within each tracking pass",
    )
    g.add_argument(
        "--max-window-side",
        type=int,
        default=None,
        help="maximum tracking window side in pixels before rescaling frames to working "
        "resolution (default: 1008; 0 preserves native window resolution)",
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


def add_points_args(g) -> None:
    """`--points` and `--detect`, shared by both commands; `main` and `main_movie` read the file
    with `cellsam3.read_points` and refuse `--detect` without `--points` (`_read_points_arg`)."""
    g.add_argument(
        "--points",
        default=None,
        metavar="FILE.csv",
        help="CSV of clicks with the columns cell,frame,y,x[,label]; tracks only the "
        "clicked cells (with --detect, also the cells the text prompt finds)",
    )
    g.add_argument(
        "--detect",
        action="store_true",
        help="with --points: also track every cell the text prompt finds; clicked cells "
        "replace or add to them",
    )


def add_run_args(g) -> None:
    """The run flags (frame limit, GPU budget and fit, offload, report file), shared by both
    commands. `--no-auto-fit` and `--offload` go through `config_overrides`, so they count as
    the user's choice (`TrackingConfig.user_set`) and the GPU fitter leaves them alone."""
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
        help="GPU memory budget in GiB that the run is fitted to by chunking (0 = 95%% of "
        "available GPU capacity); with --no-auto-fit, a run predicted above it is refused",
    )
    g.add_argument(
        "--no-auto-fit",
        dest="auto_fit",
        action="store_false",
        default=None,  # None = not given: the config's auto_fit (True) stays
        help="do not fit the run to the GPU: keep the config as given; a run predicted "
        "above the budget is refused",
    )
    g.add_argument(
        "--offload",
        action="store_true",
        help="offload_video and offload_state: keep the video and the tracker state in "
        "host memory; slower, and measured to lower the per-window GPU peak by only ~1%%",
    )
    g.add_argument("--report", default=None, help="write the run report (JSON) here")


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog, description="Track a CTC image sequence and write a CTC RES folder."
    )
    ap.add_argument(
        "--input", required=True, help="sequence folder with the t*.tif frames"
    )
    ap.add_argument("--output", required=True, help="new or empty RES folder, separate from the input")
    weights = ap.add_argument_group("weights")
    tracking = ap.add_argument_group("tracking")
    add_points_args(ap.add_argument_group("points"))
    gpu = ap.add_argument_group("advanced: GPU memory and tracker pool (the GPU fitter sets these)")
    obj = ap.add_argument_group("advanced: object step and CTC benchmark (see docs/BENCHMARK.md)")
    add_weight_args(weights, objects_group=obj)
    add_config_args(tracking, advanced=gpu)
    obj.add_argument(
        "--dataset",
        default=None,
        help=f"CTC dataset name; selects a preset. One of {', '.join(PRESETS)}. "
        "Default: the name of the input folder's parent, if it is one of these",
    )
    g = ap.add_argument_group("run")
    add_run_args(g)
    g.add_argument(
        "--work-dir",
        default=None,
        help="unused (tracking keeps no intermediate files); accepted for old command lines",
    )
    return ap


def build_movie_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """The `track-movie` parser: the weight, config and run flags of `track`, plus the movie
    flags. No `--dataset`: a movie file has no CTC folder name to take a preset from."""
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Track a TIFF or .npy movie; write a CTC RES folder, a label stack, the "
        "run report and, with --overlay, an overlay movie.",
    )
    ap.add_argument("--input", required=True, help="movie file (.tif, .tiff or .npy)")
    ap.add_argument(
        "--output",
        required=True,
        help="new or empty output folder (RES/, labels.tif, report.json, overlay)",
    )
    g = ap.add_argument_group("movie")
    g.add_argument(
        "--channel",
        type=int,
        default=None,
        help="channel to track; required when the movie has more than one",
    )
    g.add_argument(
        "--time-axis",
        default=None,
        help="TIFF axis letter to read as time, e.g. S for a 3- or 4-frame stack that "
        "tifffile reports as SYX",
    )
    g.add_argument(
        "--overlay",
        action="store_true",
        help="also write overlay.mp4 (overlay.gif without imageio[ffmpeg])",
    )
    g.add_argument(
        "--fps", type=int, default=8, help="overlay frame rate (default %(default)s)"
    )
    weights = ap.add_argument_group("weights")
    tracking = ap.add_argument_group("tracking")
    add_points_args(ap.add_argument_group("points"))
    gpu = ap.add_argument_group("advanced: GPU memory and tracker pool (the GPU fitter sets these)")
    obj = ap.add_argument_group("advanced: object step and CTC benchmark (see docs/BENCHMARK.md)")
    add_weight_args(weights, objects_group=obj)
    add_config_args(tracking, prompt_default="wholecell", advanced=gpu)
    add_run_args(ap.add_argument_group("run"))
    return ap


def config_overrides(a: argparse.Namespace) -> dict:
    """The `TrackingConfig` overrides given by the `add_config_args`/`add_run_args` flags.

    None = not given (the base config's value stays). Asking for `chunk_frames` turns off the
    capped-window re-track, and vice versa, because the two are exclusive. `--offload` sets
    both offload fields (the video and the tracker state go to host memory). The calibration
    measured that this lowers the per-window GPU peak by only about 1%, so it is a user knob,
    not a lever of the GPU fit.
    """
    offload = True if a.offload else None
    kw = dict(
        diameter=a.diameter,
        max_num_objects=a.max_num_objects,
        chunk_frames=a.chunk_frames,
        frame_batch_size=a.frame_batch_size,
        max_window_side=a.max_window_side,
        preserve_conditioning=a.preserve_conditioning,
        chunk_when_capped=a.chunk_when_capped,
        capped_pool=a.capped_pool,
        prompt=a.prompt,
        limit_frames=a.limit_frames,
        max_gpu_gib=a.max_gpu_gib,
        auto_fit=a.auto_fit,
        offload_video=offload,
        offload_state=offload,
    )
    # asking for chunk_frames replaces the preset's capped-window re-track, and vice versa
    if a.chunk_frames and a.chunk_when_capped is None:
        kw["chunk_when_capped"] = 0
    if a.chunk_when_capped and a.chunk_frames is None:
        kw["chunk_frames"] = 0
    return kw


def config_from_args(a: argparse.Namespace) -> tuple[TrackingConfig, str | None]:
    """The effective config and dataset name for parsed CLI arguments."""
    dataset = a.dataset or Path(a.input).resolve().parent.name
    base = preset(dataset) if dataset in PRESETS else TrackingConfig()
    if dataset in PRESETS:
        print(f"preset: {dataset}", flush=True)
    cfg = base.with_overrides(**config_overrides(a))
    cfg.validate()
    return cfg, dataset


def movie_config_from_args(a: argparse.Namespace) -> TrackingConfig:
    """The effective config for parsed `track-movie` arguments: `TrackingConfig()` with the
    flags applied (no preset: a movie file has no CTC dataset name)."""
    cfg = TrackingConfig().with_overrides(**config_overrides(a))
    cfg.validate()
    return cfg


def weights_from_args(a: argparse.Namespace) -> Weights:
    """The checkpoints named by the `add_weight_args` flags, for both commands.

    Also sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless the user set it.
    Expandable segments avoid allocator fragmentation across the many windows of a sequence;
    it is set here, before the model is built, because the CUDA caching allocator reads it
    once, at its first allocation.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return Weights(
        detector=a.weights,
        backbone=a.backbone_ckpt,
        tracker=a.tracker_ckpt,
        lineage=a.lineage_ckpt,
    )


def _stop_on_gpu_memory(prog: str | None, run) -> int:
    """`run()`, which returns 0; a GPU memory stop ends with one clear line and exit 1.

    A run refused before tracking because its GPU estimate exceeds the budget
    (`GPUBudgetError`, with `--no-auto-fit`) prints its message. A run that ran out of GPU
    memory prints the traceback and then the message, so the message is the last line, not a
    traceback: `OutOfGPUMemory` (a window after the retries, or the diameter estimate) its
    own, and any other CUDA OOM (for example a window with `--no-auto-fit`) a fixed one. Every
    other error propagates unchanged, a host-memory `MemoryError` included.
    """
    from cellsam3.video.sequence import GPUBudgetError, OutOfGPUMemory, _is_oom

    name = prog or "cellsam3.video.run"
    try:
        return run()
    except GPUBudgetError as e:
        print(f"{name}: stopped: {e}", file=sys.stderr, flush=True)
    except Exception as e:
        if not (isinstance(e, OutOfGPUMemory) or _is_oom(e)):
            raise
        traceback.print_exc()
        why = (
            str(e)
            if isinstance(e, OutOfGPUMemory)
            else "CUDA out of memory outside the per-window retry (for example a window "
            "with --no-auto-fit); leave the fit on, or use a GPU with more free memory"
        )
        print(f"{name}: stopped: {why}", file=sys.stderr, flush=True)
    return 1


def main(argv=None, prog: str | None = None) -> int:
    ap = build_parser(prog)
    a = ap.parse_args(argv)
    cfg, dataset = config_from_args(a)
    points = _read_points_arg(ap, a)

    def run() -> int:
        report = track(
            a.input,
            a.output,
            weights_from_args(a),
            cfg,
            a.lineage_config,
            dataset=dataset,
            points=points,
            detect=a.detect,
            objects=a.objects,
            df_no_det=a.df_no_det,
            strict_objects=a.strict_objects,
        )
        _write_report(a.report, cfg, report)
        _warn_objects_failed(prog, report)
        return 0

    return _stop_on_gpu_memory(prog, run)


def main_movie(argv=None, prog: str | None = None, *, demo=None) -> int:
    """`cellsam3 track-movie`: parse the flags and run `track_movie`.

    The config starts from `TrackingConfig()` (`movie_config_from_args`). `demo` is an
    already-built model, for tests; omitted, it is built from the weight flags.
    """
    ap = build_movie_parser(prog)
    a = ap.parse_args(argv)
    cfg = movie_config_from_args(a)
    points = _read_points_arg(ap, a)

    def run() -> int:
        report = track_movie(
            a.input,
            a.output,
            weights_from_args(a),
            cfg,
            a.lineage_config,
            channel=a.channel,
            time_axis=a.time_axis,
            overlay=a.overlay,
            fps=a.fps,
            demo=demo,
            points=points,
            detect=a.detect,
            objects=a.objects,
            df_no_det=a.df_no_det,
            strict_objects=a.strict_objects,
        )
        _write_report(a.report, cfg, report)
        _warn_objects_failed(prog, report)
        return 0

    return _stop_on_gpu_memory(prog, run)


def _warn_objects_failed(prog: str | None, report: dict) -> None:
    """After a run whose object step failed: one stderr line that says the output is the
    tracker labels. The exit code stays 0; the report holds `objects.mode == "failed"`."""
    o = report.get("objects") if isinstance(report, dict) else None
    if isinstance(o, dict) and o.get("mode") == "failed":
        print(
            f"{prog or 'cellsam3.video.run'}: warning: the object step failed at stage "
            f"{o.get('stage')!r} ({o.get('error')}); the output is the tracker labels "
            "(see objects in the report)",
            file=sys.stderr,
            flush=True,
        )


def _read_points_arg(ap: argparse.ArgumentParser, a: argparse.Namespace):
    """The clicks of `--points` (None without it), read before any model is built.

    `--detect` without `--points` ends the command with a usage error (exit 2): it has no
    clicks to add.
    """
    if a.detect and not a.points:
        ap.error("--detect needs --points FILE.csv: it adds the clicked cells")
    if not a.points:
        return None
    from cellsam3.io import read_points

    return read_points(a.points)


def _write_report(path, cfg: TrackingConfig, report: dict) -> None:
    """`--report`: the effective config and the run report as one JSON file."""
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            {"config": asdict(cfg), "report": report},
            f,
            indent=2,
            default=_json_default,
        )


def _json_default(o):
    """`config.user_set` is a frozenset: written as a sorted list so reports diff cleanly."""
    return sorted(o) if isinstance(o, frozenset) else str(o)


if __name__ == "__main__":
    raise SystemExit(main())
