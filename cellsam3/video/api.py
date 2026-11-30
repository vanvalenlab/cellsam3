"""Array API for video tracking: numpy frames in, a tracked label volume out.

    from cellsam3.video import load_video_model, track_video, write_ctc

    demo = load_video_model(detector="ckpt_final_step03500.pt", backbone="soup_15_34.pt",
                            tracker="sam3.1_multiplex.pt", lineage="lineage.pt")  # optional
    result = track_video(demo, frames, text_prompt="nuclear")  # diameter estimated
    result.labels   # (T, H, W) int32, ids persistent over time
    write_ctc(result, "01_RES")

Without `cell_diameter` (or a preset) the diameter is measured from the frames by the same
detector that tracks (`scale.estimate_diameter`); `cell_diameter=30` skips that step.
`track_video(demo, frames, points=P, cell_diameter=30)` tracks only the cells clicked in `P`;
`result.prompt_labels` maps each clicked cell to its labels. `detect=True` (with a text prompt)
tracks every cell the text prompt finds, plus the clicked cells.

The lineage checkpoint passed to `load_video_model` is kept on the returned model as the
attribute `lineage_ckpt` (None = no parent links); `track_video(..., lineage=...)` overrides
it for one call. The model and SAM 3 are imported only when a function needs them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cellsam3.video.config import LineageConfig, TrackingConfig, Weights, preset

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
    lineage: str | None = None,
    *,
    backbone: str | None = None,
    detector: str | None = None,
    max_num_objects: int = 768,
    use_fa3: bool = False,
):
    """Build the tracking model from its checkpoints (see `cellsam3.video.model.build_model`).

    `weights` is the detector-slot checkpoint (tracker format, keys `detector.*` and
    `tracker.model.*`, e.g. `ckpt_l140_graft_Ffinal.pt`); `detector=` is the old name of the
    same argument. `tracker` is the stock SAM 3.1 multiplex checkpoint. `backbone` (optional)
    is an image-format cell checkpoint overlaid first; the strict load of `weights` overwrites
    all of it, so it only sets the query count, which otherwise comes from `weights`.
    `lineage` is the optional lineage checkpoint; it is stored on the returned model as
    `lineage_ckpt`, and `track_video` then adds parent links. Requires SAM 3 and a CUDA GPU.
    """
    from cellsam3.video.model import build_model

    if detector is not None:
        if weights is not None and str(weights) != str(detector):
            raise ValueError("pass weights= or its old name detector=, not both")
        weights = detector
    if not weights:
        raise ValueError("weights (the detector-slot checkpoint) is required")
    if not tracker:
        raise ValueError("tracker (the SAM 3.1 multiplex checkpoint) is required")
    demo = build_model(
        Weights(detector=weights, backbone=backbone, tracker=tracker),
        max_num_objects=max_num_objects,
        use_fa3=use_fa3,
    )
    demo.lineage_ckpt = str(lineage) if lineage else None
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
    lineage_config: LineageConfig | None = None,
    points=None,
    detect: bool = False,
    verbose: bool = True,
    **overrides,
) -> TrackedVideo:
    """Track a sequence of 2D frames -> `TrackedVideo`.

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

    Parent links are added when `lineage` (a lineage scorer checkpoint) is given, else when
    `demo.lineage_ckpt` is set (see `load_video_model`); `lineage_config` sets that step.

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
    merge, so a text label that no clicked mask touches keeps its masks (before the lineage
    step; lineage can cut tracks differently). The frames before a cell's first click come
    from the text labels. A clicked cell keeps the earlier frames of the first text label
    that it replaces, under its own id (adoption), when that text label ends before the
    cell's first frame and no other clicked cell replaced it before
    (`report["prompts"]["per_cell"][cell]["adopted_text_track"]` gives the frames,
    `why_not_adopted` the reason when there are none, `clipped` the clips of the cell's mask
    on other cells). It needs the text prompt
    (`text_prompt`, or a preset that implies one), also with `cell_diameter`.
    `report["prompts"]["merge"]` has the merge's counters and `report["prompts"]["text_write"]`
    the text tracking's assembly record. Without `points` it raises `ValueError`.

    The result holds the whole label volume in memory (T x H x W x 4 bytes, about 4 GB for
    1000 frames of 1024 x 1024). `detect=True` holds three such volumes at the merge: the text
    labels, the click labels and the result.
    """
    from cellsam3.video.config import prompt_for
    from cellsam3.video.frames import preprocess_grays, to_gray01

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
    if not isinstance(frames, np.ndarray):
        frames = list(frames)  # an iterator is read twice: here and by the lineage step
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
    ckpt = lineage if lineage is not None else getattr(demo, "lineage_ckpt", None)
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
    first probe is the whole frame, the estimate runs before the GPU fit, and no retry covers
    it, so a given diameter is the way out.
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
) -> TrackedVideo:
    """Shared by `track_video` and the folder runner (`run.track`).

    `prepared` are the frames the tracker sees (`frames.preprocess_grays` output); `raw_frames`
    the images the lineage node features read (the folder runner reads them from the files, as
    stored). `points` makes the run click-only, and with `detect` adds the clicked cells to the
    text-prompt result (`sequence.run_sequence`).
    """
    from cellsam3.video.sequence import prepare_model, run_sequence

    t0 = time.time()
    prepare_model(demo, cfg)
    # run_sequence sets the model's pool to the (fitted) config's for the run and restores it
    labels, rows, report = run_sequence(
        demo, prepared, cfg, prompt, verbose=verbose, points=points, detect=detect
    )
    clicked = "prompts" in report
    if lineage_ckpt:
        from cellsam3.video.lineage import add_parent_links

        probes = _label_probes(labels) if clicked else None
        labels, rows, report["lineage"] = add_parent_links(
            labels,
            raw_frames,
            Path(lineage_ckpt),
            lineage_config or LineageConfig(),
            verbose=verbose,
        )
        if clicked:
            _relabel_prompts(report["prompts"], labels, probes)
    report["seconds"]["total"] = round(time.time() - t0, 1)
    prompt_labels = (
        {c: list(v["labels"]) for c, v in report["prompts"]["per_cell"].items()}
        if clicked
        else {}
    )
    return TrackedVideo(
        labels=labels, rows=rows, report=report, prompt_labels=prompt_labels
    )


def _label_probes(labels) -> list:
    """Per frame, `(labels, flat index of one pixel of each)`.

    The lineage step relabels the volume in place and moves no pixel: a mother track cut at a
    division continues under a new label. Reading the probes again after it gives each old
    label's new label on every frame. Only the nonzero pixels are sorted, which is cheap for a
    click-only volume (mostly background). With `detect=True` the volume holds every text track
    too, so this is one sort of all the foreground pixels of each frame: about 40 ms for a
    1024 x 1024 frame with 30% foreground (one CPU core, measured 2026-10-29), so about 40 s
    for 1000 frames. The probes are small: two ints for each label on each frame.
    """
    out = []
    for lab in labels:
        flat = lab.ravel()
        nz = np.flatnonzero(flat)
        ids, first = np.unique(flat[nz], return_index=True)
        out.append((ids, nz[first]))
    return out


def _relabel_prompts(prompts: dict, labels, probes) -> None:
    """Map `prompts["per_cell"][cell]["labels"]` through the lineage relabel, in time order."""
    per_cell = prompts["per_cell"]
    cell_of = {lab: c for c, v in per_cell.items() for lab in v["labels"]}
    new = {c: [] for c in per_cell}
    for t, (ids, at) in enumerate(probes):
        for old, lab in zip(ids.tolist(), labels[t].ravel()[at].tolist()):
            c = cell_of.get(old)
            if c is not None and lab not in new[c]:
                new[c].append(int(lab))
    for c, labs in new.items():
        per_cell[c]["labels"] = labs


def write_ctc(result: TrackedVideo, out_dir, digits: int | None = None) -> Path:
    """Write `result` as a CTC RES folder: `mask<NNN>.tif` (uint16, zlib) and `res_track.txt`.

    `digits` is the zero padding of the mask numbers, by default `max(3, len(str(T - 1)))`.
    An existing `out_dir` is replaced. Returns `out_dir`.
    """
    import shutil

    import tifffile

    out_dir = Path(out_dir)
    labels, rows = result.labels, result.rows
    if labels.size and int(labels.max()) > MAX_CTC_LABEL:
        raise ValueError(
            f"label {int(labels.max())} does not fit a uint16 CTC mask (max {MAX_CTC_LABEL})"
        )
    if digits is None:
        digits = max(3, len(str(len(labels) - 1)))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for t in range(len(labels)):
        tifffile.imwrite(
            out_dir / f"mask{t:0{digits}d}.tif",
            labels[t].astype(np.uint16),
            compression="zlib",
        )
    lines = [f"{lab} {b} {e} {par}" for lab, b, e, par in rows.tolist()]
    (out_dir / "res_track.txt").write_text("\n".join(lines) + "\n")
    return out_dir
