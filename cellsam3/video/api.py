"""Array API for video tracking: numpy frames in, a tracked label volume out.

    from cellsam3.video import load_video_model, track_video, write_ctc

    demo = load_video_model(weights="video", lineage="lineage")  # or local .pt paths
    result = track_video(demo, frames, text_prompt="nuclear")    # diameter estimated
    result.labels   # (T, H, W) int32, ids persistent over time
    write_ctc(result, "01_RES")

`track_video` runs four stages:

1. tracking: the windowed SAM 3.1 tracker, which also records the detector's kept detections
   of every frame (`TrackingConfig.save_detections`);
2. objects: one detection map per frame (`detections.detection_maps`), terminal-frame
   admission and plain detection fusion (DF) (`cellsam3.video.objects`);
3. lineage: division inference on the admitted (term) stack: candidates, the 15-member bundle,
   the greedy decode (`cellsam3.video.lineage`);
4. output: the hybrid of the DF objects and the term objects at the division sites, checked
   with the CTC rules (`objects.validate_ctc`).

`pipeline.objects_and_lineage` runs stages 2-4. `objects=False` returns the tracker labels
(stage 1 only, every parent 0). Without a lineage bundle the output is the plain DF objects,
every parent 0 (stage 3 and the hybrid do not run).

Without `cell_diameter` (or a preset) the diameter is measured from the frames by the same
detector that tracks (`scale.estimate_diameter`); `cell_diameter=30` skips that step.
`track_video(demo, frames, points=P, cell_diameter=30)` tracks only the cells clicked in `P`;
`result.prompt_labels` maps each clicked cell to its labels. `detect=True` (with a text prompt)
tracks every cell the text prompt finds, plus the clicked cells. The click-point runs (with or
without `detect`) skip stages 2-4: their output is the tracker labels.

The lineage bundle passed to `load_video_model` is kept on the returned model as the
attribute `lineage_ckpt` (None = no lineage); `track_video(..., lineage=...)` overrides it for
one call. The model and SAM 3 are imported only when a function needs them.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cellsam3.video.config import TrackingConfig, Weights, preset

#: CTC masks are uint16, so a sequence can carry at most this many track labels.
MAX_CTC_LABEL = int(np.iinfo(np.uint16).max)


@dataclass
class TrackedVideo:
    """The result of `track_video`.

    `labels` is `(T, H, W)` int32 (0 = background, ids persistent over time); `rows` is the
    `(N, 4)` int64 CTC track table `(label, first, last, parent)`, parent 0 = none; `report`
    is the run report. `prompt_labels` is `{cell id: [labels in time order]}` for a run with
    `points`: the labels are renumbered 1..N, and a cell gets more than one label when a long
    gap splits its track; `[]` for a clicked cell with no mask on any frame. `{}` without
    points.
    """

    labels: np.ndarray
    rows: np.ndarray
    report: dict = field(default_factory=dict)
    prompt_labels: dict = field(default_factory=dict)

    @property
    def tracks(self) -> dict:
        """`{id: (first frame, last frame)}`."""
        return {int(i): (int(b), int(e)) for i, b, e, _ in self.rows.tolist()}

    @property
    def parents(self) -> dict:
        """`{id: parent id}`, 0 = no parent."""
        return {int(i): int(p) for i, _, _, p in self.rows.tolist()}

    @property
    def n_tracks(self) -> int:
        return int(len(self.rows))

    @property
    def n_frames(self) -> int:
        return int(len(self.labels))

    def __repr__(self) -> str:
        n_div = int((self.rows[:, 3] > 0).sum()) if len(self.rows) else 0
        return (
            f"TrackedVideo(frames={self.n_frames}, shape={tuple(self.labels.shape[1:])}, "
            f"tracks={self.n_tracks}, with_parent={n_div})"
        )


def load_video_model(
    weights: str | None = None,
    tracker: str | None = None,
    lineage: str | dict | None = None,
    *,
    backbone: str | None = None,
    detector: str | None = None,
    max_num_objects: int = 768,
    use_fa3: bool = False,
):
    """Build the tracking model from its checkpoints (see `cellsam3.video.model.build_model`).

    `weights` defaults to `"video"` (`cellsam3_video.pt` on `vanvalenlab/cellsam3`) when called
    with no weight arguments; `detector=` is the old name of the same argument. Because
    `cellsam3_video.pt` is an assembled checkpoint holding both
    `detector.*` and `tracker.model.*`, `tracker` is optional (`None`). `tracker`
    (`sam3.1_multiplex.pt`) is needed only when `weights` is a bare image-format detector.
    `backbone` (optional) is an image-format cell checkpoint overlaid first; the strict load of
    an assembled `weights` overwrites all of it. `lineage` is the optional division lineage bundle
    (`"lineage"`, `cellsam3_lineage.pt`, `cellsam3_lineage.pt`, or a loaded bundle
    dict); it is stored on the returned model as `lineage_ckpt`, and `track_video` then runs
    the lineage stage. If `weights` embeds a `"lineage_bundle"` entry, it is used automatically
    unless `lineage` overrides it. Requires SAM 3 and a CUDA GPU.
    """
    from cellsam3.video.model import build_model

    if detector is not None:
        if weights is not None and str(weights) != str(detector):
            raise ValueError("pass weights= or its old name detector=, not both")
        weights = detector
    if weights is None:
        if tracker is not None or backbone is not None:
            raise ValueError("weights (the video or detector checkpoint) is required")
        weights = "video"
    if not weights:
        raise ValueError("weights (the video or detector checkpoint) is required")
    demo = build_model(
        Weights(detector=weights, backbone=backbone, tracker=tracker),
        max_num_objects=max_num_objects,
        use_fa3=use_fa3,
    )
    if lineage is not None:
        demo.lineage_ckpt = lineage if isinstance(lineage, dict) else (str(lineage) if lineage else None)
    elif not hasattr(demo, "lineage_ckpt"):
        demo.lineage_ckpt = None
    return demo


def _resolve_config(
    preset_name, config, cell_diameter, text_prompt, overrides
) -> TrackingConfig:
    if config is not None and preset_name is not None:
        raise ValueError("pass either config or preset, not both")
    if config is not None:
        base = config
    elif preset_name is not None:
        base = preset(preset_name)
    else:
        base = TrackingConfig()
    cfg = base.with_overrides(diameter=cell_diameter, prompt=text_prompt, **overrides)
    cfg.validate()
    return cfg


def track_video(
    demo,
    frames,
    *,
    preset: str | None = None,
    cell_diameter: float | None = None,
    text_prompt: str | None = None,
    config: TrackingConfig | None = None,
    lineage: str | None = None,
    lineage_config=None,
    objects: bool = True,
    df_no_det: bool | None = None,
    strict_objects: bool = False,
    points=None,
    detect: bool = False,
    verbose: bool = True,
    **overrides,
) -> TrackedVideo:
    """Track a sequence of 2D frames -> `TrackedVideo`.

    For your own data, `track_video(demo, frames, text_prompt="wholecell")` (or "nuclear") is
    the recommended call; add `cell_diameter=` if you know it. `preset`, `objects`, `df_no_det`,
    `lineage_config` and `strict_objects` are the Cell Tracking Challenge benchmark settings
    (docs/BENCHMARK.md); the GPU fitter sets the memory fields of the config.

    `frames` is a `(T, H, W)` array or a sequence of `(H, W)` arrays of any dtype (scaled to
    [0, 1] as in `frames.to_gray01`); a frame that is not 2D raises `ValueError`. The config is
    `config`, else the CTC preset named `preset`, else `TrackingConfig()`; `cell_diameter`
    (native pixels), `text_prompt` ("wholecell" or "nuclear") and any other `TrackingConfig`
    field passed as a keyword override it. Without a text prompt the preset name must imply one
    (see `config.prompt_for`).

    When the resolved diameter is 0 (no `cell_diameter`, no preset, or `cell_diameter=0`), it is
    estimated from the frames with `scale.estimate_diameter`: the scale then comes from the same
    detector weights that track. The estimate is printed and stored in `report["scale"]`. If it
    fails (fewer than `scale.MIN_INSTANCES` cells on every probed window, e.g. a sparse or empty
    field), `ValueError` says what was searched and asks for `cell_diameter`; there is no
    default diameter, because a guessed scale produces masks that look like a result.

    After tracking, `objects=True` (the default) runs the object stages
    (`pipeline.objects_and_lineage`): the detection maps of the recorded detections, the
    terminal-frame admission, the plain detection fusion (DF), the division lineage and the hybrid
    output, checked with the CTC rules (a FATAL problem raises `RuntimeError`). The lineage
    runs when `lineage` (a lineage bundle path) is given, else when `demo.lineage_ckpt` is set (see
    `load_video_model`); without one the result is the plain DF objects with every parent 0.
    `lineage_config` is the lineage config (a dict or a JSON path; None = the packaged
    `lineage.json`), whose candidate parameters must give the bundle's `params_key`.
    `df_no_det=True` fuses with all-zero detection maps (plain DF and hybrid; the admission
    and the lineage read the real maps), so no detection-only object enters the output (the
    default setting for BF-C2DL-HSC and BF-C2DL-MuSC). `df_no_det=None` (the default) is True
    without a preset and for the presets in `config.DF_NO_DET_PRESETS`, and False for the
    other presets (`config.df_no_det_for`); an explicit True or False wins. `objects=False` returns the tracker labels,
    every parent 0. The object stages need the recorded detections
    (`config.save_detections`, the default); `objects=True` with it off raises `ValueError`.
    `report["objects"]` holds the stages' record (no arrays). The raw frames that the stages
    read are `frames` as float32 (a 3-D frame averaged over its last axis), not normalised.

    An error in the object stages does not lose the tracking: a warning line names the stage
    and the error, and the result is the tracker labels (every parent 0) with
    `report["objects"] = {"mode": "failed", "stage": ..., "error": ...}`. `strict_objects=True`
    raises the error instead.

    `points` are clicks: an `(N, 5)` array-like of `(cell, frame, y, x, label)`, or `(N, 4)`
    with label 1 (`cellsam3.read_points` reads them from a CSV file). `cell` is the user's id
    (an integer >= 1), `frame` counts after `limit_frames`, `y` and `x` are native pixels, and
    label 1 is on the cell, 0 off it. Then (without `detect`) only the clicked cells are
    tracked, forward from each cell's first click and backward to frame 0, and
    `result.prompt_labels` maps each cell to its labels (`sequence.run_sequence`). Each click
    is checked before any model call, and a bad one raises `ValueError` naming its row. The routing (clicks that no window holds,
    named by cell and frame) and the window pool are checked when the windows are planned:
    after the diameter estimate, before tracking. The text prompt is needed only when the
    diameter is estimated; with `cell_diameter` (or a preset) `text_prompt` can be omitted.

    `detect=True` with `points` keeps the text-prompt result and adds the clicked cells to it.
    The text tracking runs to its final labels first, as without points (its own bridging and
    gap fill). Then the clicked cells are tracked forward only, from their first click, and
    merged onto these labels (`merge.merge_click_volume`): a clicked cell replaces the text
    label that is the same cell (the masks agree, or one of its positive click points is on
    the text label), and a cell that the detector missed is added. No bridging runs after the
    merge, so a text label that no clicked mask touches keeps its masks. The frames before a
    cell's first click come from the text labels. A clicked cell keeps the earlier frames of
    the first text label that it replaces, under its own id (adoption), when that text label
    ends before the cell's first frame and no other clicked cell replaced it before
    (`report["prompts"]["per_cell"][cell]["adopted_text_track"]` gives the frames,
    `why_not_adopted` the reason when there are none, `clipped` the clips of the cell's mask
    on other cells). It needs the text prompt
    (`text_prompt`, or a preset that implies one), also with `cell_diameter`.
    `report["prompts"]["merge"]` has the merge's counters and `report["prompts"]["text_write"]`
    the text tracking's assembly record. Without `points` it raises `ValueError`.

    The click-point runs (`points`, with or without `detect`) skip the object stages and the
    lineage: their result is the tracker labels, every parent 0, and `report["objects"]`
    says so. The detection fusion replaces masks and renumbers every track, so the map from
    a clicked cell to its labels (`prompt_labels`) has no defined value after it.

    The result holds the whole label volume in memory (T x H x W x 4 bytes, about 4 GB for
    1000 frames of 1024 x 1024). `detect=True` holds three such volumes at the merge: the text
    labels, the click labels and the result.
    """
    from cellsam3.video.config import df_no_det_for, prompt_for
    from cellsam3.video.frames import preprocess_grays, to_gray01

    df_no_det = df_no_det_for(preset, df_no_det)
    if detect and points is None:
        raise ValueError(
            "detect=True needs points: it adds the clicked cells to the text-prompt result"
        )
    cfg = _resolve_config(preset, config, cell_diameter, text_prompt, overrides)
    if cfg.prompt is None:
        if preset is not None:
            prompt = prompt_for(preset)
        elif detect:
            raise ValueError(
                "text_prompt ('wholecell' or 'nuclear') is required with detect=True: it "
                "finds the cells that the clicks add to"
            )
        elif points is not None and cfg.diameter > 0:
            prompt = None  # click-only at a known scale: no text detector call
        elif points is not None:
            raise ValueError(
                "text_prompt ('wholecell' or 'nuclear') is required to estimate the cell "
                "diameter; pass cell_diameter= to track the clicks without it"
            )
        else:
            raise ValueError("text_prompt ('wholecell' or 'nuclear') is required")
    else:
        prompt = cfg.prompt
    _check_objects(cfg, objects, points)
    ckpt = lineage if lineage is not None else getattr(demo, "lineage_ckpt", None)
    loaded_bundle = None
    if bool(objects) and points is None:
        loaded_bundle, lineage_config = _validate_lineage_inputs(ckpt, lineage_config)
    if not isinstance(frames, np.ndarray):
        frames = list(frames)  # an iterator is read twice: here and by the object step
    if cfg.limit_frames:
        frames = frames[: cfg.limit_frames]
    if not len(frames):
        raise ValueError("no frames to track")
    if points is not None:
        from cellsam3.video.prompts import validate_points

        # before the preprocessing and the diameter estimate: a bad click fails at once
        points = validate_points(points, len(frames), np.shape(frames[0])[:2])
    # the [0, 1] grays are needed only to preprocess; do not hold them through the run
    prepared = preprocess_grays([to_gray01(f) for f in frames])
    cfg, est = _fill_diameter(demo, prepared, cfg, prompt, verbose)
    est_objects = (
        float(est.max_per_window)
        if (est is not None and est.max_per_window > 0)
        else None
    )
    result = _track(
        demo,
        prepared,
        frames,
        cfg,
        prompt,
        ckpt,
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
    if est is not None:
        result.report["scale"] = est.to_dict()
    return result


def _fill_diameter(demo, prepared, cfg, prompt, verbose):
    """`(cfg, estimate)`: `cfg` with its diameter measured from `prepared` when it is 0.

    Shared by `track_video` and the folder runner (`run.track`), so both estimate on the frames
    the tracker will see. A set diameter is returned untouched with estimate None. Raises
    `ValueError` ending in `scale.MISSING_DIAMETER_HINT` when the estimate fails, and
    `sequence.OutOfGPUMemory` naming the diameter flags when it runs out of GPU memory: the
    search probes progressively smaller crops after a CUDA OOM.
    """
    from cellsam3.video.scale import MISSING_DIAMETER_HINT, estimate_diameter
    from cellsam3.video.sequence import OutOfGPUMemory, _is_oom

    if cfg.diameter > 0:
        return cfg, None
    try:
        est = estimate_diameter(demo, prepared, prompt, verbose=verbose, prepared=True)
    except Exception as e:
        if not _is_oom(e):
            raise
        h, w = prepared[0].shape[:2]
        raise OutOfGPUMemory(
            f"the diameter estimate ran out of GPU memory on a {h}x{w} frame; give "
            "--diameter (CLI) or cell_diameter= (API)"
        ) from e
    if not est.ok:
        raise ValueError(
            f"could not estimate the cell diameter: {est.reason}; {MISSING_DIAMETER_HINT}"
        )
    print(
        f"scale: d_native={est.d_native:.1f} px ({est.n_frames} frames, "
        f"{est.n_instances} cells, {'converged' if est.converged else 'not converged'})",
        flush=True,
    )
    # replace, not with_overrides: a measured diameter is not one the user set (cfg.user_set)
    return replace(cfg, diameter=est.d_native), est


def _check_objects(cfg, objects: bool, points) -> None:
    """Refuse, before tracking, an object step that cannot run: it needs the detections."""
    if objects and points is None and not cfg.save_detections:
        raise ValueError(
            "the object step needs the recorded detections: set save_detections=True, or "
            "objects=False for the tracker labels only"
        )


def _validate_lineage_inputs(lineage_ckpt, lineage_config):
    """Validate and load `lineage_config` and `lineage_ckpt` before GPU tracking begins."""
    from cellsam3.video.lineage.candidates import params_key
    from cellsam3.video.lineage.predict import load_bundle
    from cellsam3.video.pipeline import _lineage_config

    has_bundle = lineage_ckpt is not None and lineage_ckpt != ""
    if not has_bundle and lineage_config is None:
        return None, None
    cfg = _lineage_config(lineage_config)
    if not has_bundle:
        return None, cfg
    key = params_key(dict(cfg["cand"]))
    return load_bundle(lineage_ckpt, params_key=key), cfg


def _track(
    demo,
    prepared,
    raw_frames,
    cfg,
    prompt,
    lineage_ckpt,
    lineage_config,
    verbose,
    points=None,
    detect=False,
    *,
    objects=True,
    df_no_det=False,
    strict_objects=False,
    loaded_bundle=None,
    objects_per_window: float | None = None,
) -> TrackedVideo:
    """Shared by `track_video` and the folder runner (`run.track`).

    `prepared` are the frames the tracker sees (`frames.preprocess_grays` output); `raw_frames`
    the raw images that the object and lineage stages read (`frames.gray_raw` of each: the
    folder runner reads them from the files with `frames.read_gray_raw`). `points` makes the
    run click-only, and with `detect` adds the clicked cells to the text-prompt result
    (`sequence.run_sequence`); both skip the object stages. `objects` runs them
    (`pipeline.objects_and_lineage`) with the lineage bundle `lineage_ckpt` (None = no lineage).
    An error in them gives the tracker result with `report["objects"]["mode"] == "failed"`
    (see `track_video`), or is raised with `strict_objects`.
    """
    from cellsam3.video.sequence import prepare_model, run_sequence
    from cellsam3.video.window import upsample_labels

    _check_objects(cfg, objects, points)
    run_objects = bool(objects) and points is None
    if run_objects and loaded_bundle is None and (
        (lineage_ckpt is not None and lineage_ckpt != "") or lineage_config is not None
    ):
        loaded_bundle, lineage_config = _validate_lineage_inputs(
            lineage_ckpt, lineage_config
        )
    t0 = time.time()
    prepare_model(demo, cfg)
    capture = {"defer_upsample": True} if run_objects else None
    # run_sequence sets the model's pool to the (fitted) config's for the run and restores it
    labels, rows, report = run_sequence(
        demo,
        prepared,
        cfg,
        prompt,
        verbose=verbose,
        points=points,
        detect=detect,
        capture=capture,
        objects_per_window=objects_per_window,
        inplace_frames=True,
    )
    # Free the preprocessed RGB uint8 frames before allocating object/lineage volumes.
    if isinstance(prepared, list):
        prepared.clear()
    clicked = "prompts" in report
    if run_objects:
        t_obj = time.time()
        stage = ["setup"]  # the stage that runs; `_objects` and the pipeline advance it
        native_hw = capture.get("native_shape", labels.shape[1:])
        try:
            labels, rows, report["objects"] = _objects(
                labels,
                rows,
                capture,
                raw_frames,
                lineage_ckpt,
                lineage_config,
                df_no_det,
                verbose,
                stage=stage,
                loaded_bundle=loaded_bundle,
            )
        except MemoryError:
            raise
        except Exception as e:
            if strict_objects:
                raise
            if labels.shape[1:] != tuple(native_hw):
                labels = upsample_labels(labels, native_hw)
            report["objects"] = {
                "mode": "failed",
                "stage": stage[0],
                "error": f"{type(e).__name__}: {e}",
                "df_no_det": bool(df_no_det),
            }
            print(
                f"WARNING: object step failed at stage {stage[0]!r} "
                f"({type(e).__name__}: {e}); the output is the tracker labels "
                "(every parent 0)",
                flush=True,
            )
            report["seconds"]["objects"] = round(time.time() - t_obj, 1)
        else:
            report["seconds"]["objects"] = round(
                sum(report["objects"]["seconds"].values()), 1
            )
        del capture
    else:
        why = "objects=False" if not objects else "click-point run"
        report["objects"] = {"mode": "skipped", "why": why}
        if lineage_ckpt is not None and verbose:
            print(f"lineage: not run ({why}); every parent is 0", flush=True)
    report["seconds"]["total"] = round(time.time() - t0, 1)
    prompt_labels = (
        {c: list(v["labels"]) for c, v in report["prompts"]["per_cell"].items()}
        if clicked
        else {}
    )
    return TrackedVideo(
        labels=labels, rows=rows, report=report, prompt_labels=prompt_labels
    )


def _objects(
    labels,
    rows,
    capture,
    raw_frames,
    lineage_ckpt,
    lineage_config,
    df_no_det,
    verbose,
    *,
    stage=None,
    loaded_bundle=None,
):
    """Stages 2-4 on a text run: detection maps -> `pipeline.objects_and_lineage`.

    Returns `(labels int32, rows int64, info)`; `info["detections"]` is added. `stage`, a
    one-item list, receives the name of the stage that runs ("detections", "raw_frames", then
    those of `objects_and_lineage`), so a caller can name the stage of an error."""
    if stage is None:
        stage = [""]
    from cellsam3.video.detections import detection_maps
    from cellsam3.video.frames import gray_raw
    from cellsam3.video.pipeline import objects_and_lineage
    from cellsam3.video.window import resize_frame, upsample_labels

    T, work_h, work_w = labels.shape
    native_h, native_w = capture.get("native_shape", (work_h, work_w))
    plan = capture["plan"]
    if (int(plan.native_h), int(plan.native_w)) != (work_h, work_w):
        raise RuntimeError(
            f"plan {plan.native_h}x{plan.native_w} vs labels {work_h}x{work_w}"
        )
    dets_list = capture.pop("detections", None)
    if dets_list is None:
        raise RuntimeError("no detections were recorded (save_detections is off)")
    n_windows = len(dets_list)
    t0 = time.time()
    stage[0] = "detections"
    det = detection_maps(dets_list, work_h, work_w, T)
    del dets_list
    t_det = round(time.time() - t0, 2)
    bundle_arg = (
        loaded_bundle
        if loaded_bundle is not None
        else (
            lineage_ckpt
            if lineage_ckpt is not None and lineage_ckpt != ""
            else None
        )
    )
    raw = None
    if bundle_arg is not None:
        stage[0] = "raw_frames"
        raw = np.empty((T, work_h, work_w), dtype=np.float32)
        float_input = False
        for t in range(T):
            f_t = raw_frames[t]
            if t == 0 and np.issubdtype(np.asarray(f_t).dtype, np.floating):
                float_input = True
            gray = gray_raw(f_t)
            if gray.shape != (native_h, native_w):
                raise ValueError(
                    f"raw frame {t} has shape {gray.shape}, expected {(native_h, native_w)}"
                )
            if (work_h, work_w) != (native_h, native_w):
                gray = resize_frame(gray, (work_h, work_w)).astype(
                    np.float32, copy=False
                )
            raw[t] = gray
        if float_input and raw.size:
            finite = raw[np.isfinite(raw)]
            if finite.size and float(finite.min()) >= -0.5 and 0.0 < float(finite.max()) <= 1.5:
                raw *= 255.0
    out, out_rows, info = objects_and_lineage(
        labels,
        rows,
        det,
        raw,
        bundle=bundle_arg,
        lineage_cfg=lineage_config,
        df_no_det=df_no_det,
        verbose=verbose,
        stage=stage,
    )
    if (work_h, work_w) != (native_h, native_w):
        out = upsample_labels(out, (native_h, native_w))
    info["detections"] = {
        "n_windows": n_windows,
        "empty_frames": int(sum(1 for t in range(T) if not det[t].any())),
    }
    info["seconds"] = {"detections": t_det, **info["seconds"]}
    info["lineage_ckpt"] = (
        str(lineage_ckpt)
        if isinstance(lineage_ckpt, (str, Path)) and lineage_ckpt
        else ("<embedded>" if isinstance(lineage_ckpt, dict) else None)
    )
    return out.astype(np.int32), np.asarray(out_rows, np.int64).reshape(-1, 4), info


def _check_output_dir(path: Path) -> None:
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise FileExistsError(f"Output must be a new or empty directory: {path}")


@contextmanager
def _stage_output_dir(path: Path):
    _check_output_dir(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "output"
        staged.mkdir()
        yield staged
        # Renaming a directory atomically refuses a concurrent nonempty destination.
        staged.replace(path)


def write_ctc(result: TrackedVideo, out_dir, digits: int | None = None) -> Path:
    """Write `result` as a CTC RES folder: `mask<NNN>.tif` (uint16, zlib) and `res_track.txt`.

    `digits` is the zero padding of the mask numbers, by default `max(3, len(str(T - 1)))`.
    Supply a new or empty output directory. Returns `out_dir`.
    """
    import tifffile

    out_dir = Path(out_dir)
    labels, rows = result.labels, result.rows
    if labels.size and int(labels.max()) > MAX_CTC_LABEL:
        raise ValueError(
            f"label {int(labels.max())} does not fit a uint16 CTC mask (max {MAX_CTC_LABEL})"
        )
    if digits is None:
        digits = max(3, len(str(len(labels) - 1)))
    with _stage_output_dir(out_dir) as staged:
        for t in range(len(labels)):
            tifffile.imwrite(
                staged / f"mask{t:0{digits}d}.tif",
                labels[t].astype(np.uint16),
                compression="zlib",
            )
        lines = [f"{lab} {b} {e} {par}" for lab, b, e, par in rows.tolist()]
        (staged / "res_track.txt").write_text(("\n".join(lines) + "\n") if lines else "")
    return out_dir
