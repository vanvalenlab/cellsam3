"""Configuration for the tracking pipeline: one dataclass plus per-dataset presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

#: Apparent cell diameter (pixels, in model space) that the detector was trained at.
TARGET_DIAM = 80.0
#: Side length of the square model input.
MODEL_INPUT = 1008


@dataclass(frozen=True)
class Weights:
    """Checkpoint files. All three are required to build the model."""

    detector: str | None = (
        None  # full detector state dict, loaded over the overlaid model
    )
    backbone: str | None = None  # cell backbone (and detector head) checkpoint
    tracker: str | None = None  # SAM 3.1 multiplex tracker checkpoint
    lineage: str | None = None  # optional lineage scorer; enables parent links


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
    max_gpu_gib: float = 0.0  # 0 = 95% of the visible device
    max_store_gib: float = 48.0  # host label-store budget
    limit_frames: int | None = None  # debug: track only the first N frames
    offload_video: bool = False
    offload_state: bool = False
    # True: `run_sequence` fits the run to the GPU (chunks; see fit.py) and
    # retries a window that runs out of memory. False: a run over budget is refused instead.
    auto_fit: bool = True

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


@dataclass(frozen=True)
class LineageConfig:
    """Parent-link step. Candidate parameters must match the lineage checkpoint."""

    bias: float = -1.0  # decode bias applied to the scorer's event logits
    cand: dict = field(
        default_factory=lambda: dict(
            K=8,
            adj_diam=5.0,
            gap=2,
            max_pairs=28,
            min_area=20.0,
            orphan=False,
            ambig_window=2,
            oracle_slack=2,
        )
    )
    min_cycle: int = 2  # minimum frames between two divisions of one mother
    solver: str = "milp"  # "milp" or "greedy"
    time_limit: float = 60.0  # seconds per MILP solve


# Per-dataset settings for the 2D Cell Tracking Challenge sets: diameter in pixels, tracker
# pool size and chunking. "std" sets use the capped-window re-track; the two brightfield sets
# with thousands of frames chunk every window.
_STD = dict(max_num_objects=768, chunk_frames=0, chunk_when_capped=441, capped_pool=384)
_BF = dict(max_num_objects=384, chunk_frames=441, chunk_when_capped=0)
PRESETS: dict[str, dict] = {
    "Fluo-N2DL-HeLa": dict(diameter=23.3, **_STD),
    "Fluo-N2DH-SIM+": dict(diameter=47.0, **_STD),
    "Fluo-N2DH-GOWT1": dict(diameter=67.6, **_STD),
    "PhC-C2DL-PSC": dict(diameter=12.0, **_STD),
    "DIC-C2DH-HeLa": dict(diameter=123.6, **_STD),
    "Fluo-C2DL-MSC": dict(diameter=98.9, **_STD),
    "PhC-C2DH-U373": dict(diameter=48.3, **_STD),
    "BF-C2DL-HSC": dict(diameter=18.3, **_BF),
    "BF-C2DL-MuSC": dict(diameter=32.0, **_BF),
}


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
    "LineageConfig",
    "Weights",
    "PRESETS",
    "preset",
    "prompt_for",
    "TARGET_DIAM",
    "MODEL_INPUT",
]
