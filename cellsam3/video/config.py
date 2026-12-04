"""Configuration for the tracking pipeline: one dataclass plus per-dataset presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

#: Apparent cell diameter (pixels, in model space) that the detector was trained at.
TARGET_DIAM = 80.0
#: Side length of the square model input.
MODEL_INPUT = 1008


@dataclass(frozen=True)
class Weights:
    """Checkpoint files for the video tracking pipeline.

    `detector` (`cellsam3_video.pt`) is required. When `detector`
    is an assembled checkpoint holding both `detector.*` and `tracker.model.*`, `tracker` is
    optional (`None` builds the architecture directly and loads `detector` strictly). `tracker`
    (`sam3.1_multiplex.pt`) is required only when `detector` is a bare image-format checkpoint.
    `lineage` (`cellsam3_lineage.pt`) enables parent links.
    """

    # assembled tracker-format state dict (keys `detector.*`, `tracker.model.*`), or bare
    # image-format detector when `tracker` is also provided
    detector: str | None = None
    # optional image-format checkpoint overlaid first; the strict load of `detector`
    # overwrites it, so it only sets the query count (default: from `detector`)
    backbone: str | None = None
    tracker: str | None = None  # optional stock SAM 3.1 multiplex tracker checkpoint
    lineage: str | None = None  # optional division lineage bundle; enables parent links


@dataclass(frozen=True)
class TrackingConfig:
    """Every tracking parameter. Defaults reproduce the standard CTC command line."""

    # --- per-dataset -------------------------------------------------------------------
    # median cell diameter in native pixels; 0 = estimate from the frames (see scale.py)
    diameter: float = 0.0
    max_num_objects: int = 768  # tracker object pool per window
    chunk_frames: int = 0  # >0: re-initialise the tracker every N frames
    chunk_when_capped: int = (
        441  # >0: re-track a window in chunks of N when its pool filled
    )
    capped_pool: int = 384  # object pool used for that re-track
    prompt: str | None = (
        None  # "wholecell" or "nuclear"; derived from the dataset name if unset
    )

    # --- windows -----------------------------------------------------------------------
    target: float = TARGET_DIAM
    overlap: float = 0.4

    # --- seeding -----------------------------------------------------------------------
    reseed_every: int = 10  # probe stride for windows that detect nothing early on

    # --- identity across windows and chunk seams --------------------------------------
    link_iou: float = 0.1  # chunk-seam identity matching
    stitch_iou: float = 0.5
    min_coobs: int = 8
    owner_hysteresis: float = 0.05

    # --- clean-up and output -----------------------------------------------------------
    min_area: int = 40  # per-window object area floor
    min_area_canvas: int = 40  # area floor after windows are merged
    bridge_max_gap: int = 8  # join track fragments separated by <= N frames
    bridge_max_move: float = 0.5  # cell diameters per frame of gap
    # record the detector's kept detections of every frame (text path) in `Shard.dets`, for the
    # detection maps of the object step; doubles the host label store, never changes the tracks
    save_detections: bool = True

    # --- guards ------------------------------------------------------------------------
    max_gpu_gib: float = 0.0  # 0 = 95% of available GPU capacity
    max_store_gib: float = 48.0  # host label-store budget
    limit_frames: int | None = None  # debug: track only the first N frames
    offload_video: bool = False
    offload_state: bool = False
    # True: `run_sequence` fits the run to the GPU (chunks; see fit.py) and
    # retries a window that runs out of memory. False: a run over budget is refused instead.
    auto_fit: bool = True

    # Optional frame microbatch for grounding and mask postprocessing within a pass.
    frame_batch_size: int | None = field(default=None, kw_only=True)

    # Maximum native window side before rescaling frames to working resolution;
    # 0 preserves native-resolution windows.
    max_window_side: int = field(default=MODEL_INPUT, kw_only=True)

    preserve_conditioning: bool = field(default=False, kw_only=True)

    # --- provenance --------------------------------------------------------------------
    # fields set through `with_overrides`; the GPU fitter never changes them (fit.user_fields)
    user_set: frozenset = frozenset()

    def validate(self) -> None:
        # 0 is valid: `track_video` and `run.track` estimate it from the frames, and
        # `run_sequence` refuses a config whose diameter is still 0
        if self.diameter < 0:
            raise ValueError(
                "diameter (median cell diameter in pixels) must be >= 0 "
                "(0 = estimate from the frames)"
            )
        if self.chunk_frames > 0 and self.chunk_when_capped > 0:
            raise ValueError(
                "chunk_frames and chunk_when_capped are exclusive; set one to 0"
            )
        if self.frame_batch_size is not None and (
            type(self.frame_batch_size) is not int or self.frame_batch_size < 1
        ):
            raise ValueError("frame_batch_size must be a positive integer")
        if not (
            type(self.max_window_side) is int
            and (self.max_window_side == 0 or self.max_window_side >= 64)
        ):
            raise ValueError(
                "max_window_side must be 0 (uncapped) or an integer >= 64"
            )
        if self.reseed_every < 0:
            raise ValueError("reseed_every must be >= 0 (0 disables the re-seed scan)")
        if self.prompt not in (None, "wholecell", "nuclear"):
            raise ValueError("prompt must be 'wholecell' or 'nuclear'")

    def with_overrides(self, **kw) -> "TrackingConfig":
        """A copy with the non-None `kw` applied, and their names added to `user_set`.

        None means "not given" (an omitted CLI flag or keyword), so it neither overrides nor
        counts as the user's choice. The names are recorded because a value the user asked for
        is final: the GPU fitter (`fit.fit_config`) changes only fields left alone, and a
        default value passed explicitly (e.g. `max_num_objects=768`) is otherwise
        indistinguishable from the default.
        """
        if "user_set" in kw:
            raise TypeError(
                "user_set is recorded by with_overrides; it cannot be passed to it"
            )
        applied = {k: v for k, v in kw.items() if v is not None}
        return replace(self, **applied, user_set=self.user_set | frozenset(applied))


# Per-dataset settings for the 2D Cell Tracking Challenge sets: diameter in pixels, tracker
# pool size and chunking. "std" sets use the capped-window re-track; the two brightfield sets
# with thousands of frames chunk every window and offload video/state to host RAM.
_STD = dict(max_num_objects=768, chunk_frames=0, chunk_when_capped=441, capped_pool=384)
_BF_BASE = dict(
    max_num_objects=768,
    chunk_when_capped=0,
    offload_video=True,
    offload_state=True,
)
PRESETS: dict[str, dict] = {
    "Fluo-N2DL-HeLa": dict(diameter=23.3, **_STD),
    "Fluo-N2DH-SIM+": dict(diameter=47.0, **_STD),
    "Fluo-N2DH-GOWT1": dict(diameter=67.6, **_STD),
    "PhC-C2DL-PSC": dict(diameter=12.0, **_STD),
    "DIC-C2DH-HeLa": dict(diameter=123.6, **_STD),
    "Fluo-C2DL-MSC": dict(diameter=98.9, **_STD),
    "PhC-C2DH-U373": dict(diameter=48.3, **_STD),
    "BF-C2DL-HSC": dict(diameter=18.3, chunk_frames=294, **_BF_BASE),
    "BF-C2DL-MuSC": dict(diameter=32.0, chunk_frames=100, **_BF_BASE),
}

#: Presets that the tracker runs with `df_no_det` (detection fusion on all-zero detection
#: maps). It is a run setting of the object step, not a `TrackingConfig` field; see
#: `df_no_det_for`. Runs without a preset also use `df_no_det`.
DF_NO_DET_PRESETS = frozenset({"BF-C2DL-HSC", "BF-C2DL-MuSC"})


def df_no_det_for(name: str | None, df_no_det: bool | None = None) -> bool:
    """The `df_no_det` of a run: `df_no_det` when given (the user's value wins), else False
    for the presets that are not in `DF_NO_DET_PRESETS`, and True for every other name or None.

    Without a preset, the detection-only objects stay out of the output: on data outside the
    CTC presets (macrophage movies, 2026-12-04) they made 3 to 6 times more tracks than the
    tracker, most of them 1 frame long, and the same cell got new labels."""
    if df_no_det is not None:
        return bool(df_no_det)
    return name not in PRESETS or name in DF_NO_DET_PRESETS


def preset(name: str) -> TrackingConfig:
    """Config for a named CTC dataset (see `PRESETS`)."""
    if name not in PRESETS:
        raise KeyError(f"no preset for {name!r}; known: {sorted(PRESETS)}")
    return TrackingConfig(**PRESETS[name])


def prompt_for(dataset_name: str) -> str:
    """Text prompt implied by a CTC dataset name: `C2D*` = whole cells, `N2D*` = nuclei."""
    parts = dataset_name.split("-")
    tag = parts[1] if len(parts) > 1 else ""
    if tag.startswith("N2D"):
        return "nuclear"
    if tag.startswith("C2D"):
        return "wholecell"
    raise ValueError(
        f"cannot derive the prompt from {dataset_name!r}: pass prompt='wholecell' or 'nuclear'"
    )


__all__ = [
    "TrackingConfig",
    "Weights",
    "PRESETS",
    "DF_NO_DET_PRESETS",
    "df_no_det_for",
    "preset",
    "prompt_for",
    "TARGET_DIAM",
    "MODEL_INPUT",
]
