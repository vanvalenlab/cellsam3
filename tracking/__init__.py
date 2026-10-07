"""Video tracking for CellSAM3: CTC image sequence -> CTC RES folder (masks plus res_track.txt).

Entry points: `python -m tracking.run` and `tracking.track(...)`.
"""

from tracking.config import PRESETS, LineageConfig, TrackingConfig, Weights, preset


def track(*args, **kwargs):
    """See `tracking.run.track`. Imported lazily so that `import tracking` needs no GPU stack."""
    from tracking.run import track as _track

    return _track(*args, **kwargs)


__all__ = ["track", "TrackingConfig", "LineageConfig", "Weights", "PRESETS", "preset"]
