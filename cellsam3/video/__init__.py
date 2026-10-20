"""Video tracking for CellSAM3: CTC image sequence -> CTC RES folder (masks plus res_track.txt).

Entry points: `cellsam3 track ...`, `python -m cellsam3.video.run` and
`cellsam3.video.track(...)`.
"""

from cellsam3.video.config import PRESETS, LineageConfig, TrackingConfig, Weights, preset


def track(*args, **kwargs):
    """See `cellsam3.video.run.track`. Imported lazily so that `import cellsam3.video` needs no
    GPU stack."""
    from cellsam3.video.run import track as _track

    return _track(*args, **kwargs)


__all__ = ["track", "TrackingConfig", "LineageConfig", "Weights", "PRESETS", "preset"]
