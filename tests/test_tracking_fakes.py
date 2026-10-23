"""Shared fixtures for the tracking tests: a scripted stand-in for the SAM 3.1 predictor and
synthetic CTC-style sequences. No model, weights or `sam3` package are needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


class FakeDemo:
    """Scripted predictor with the calls `track_window` makes.

    `scene(frame_idx)` returns `[(key, bool mask)]`, the objects visible on that frame. Object
    ids are `key + 100 * n_init`, so ids change after every re-initialisation, as in SAM 3
    where ids are re-used per state. `lose_at` is a set of frames at which propagation raises
    the "No points are provided" error once.
    """

    def __init__(self, scene, lose_at=()):
        self.scene = scene
        self.lose_at = set(lose_at)
        self.max_num_objects = 768
        self.n_init = 0
        self.prompts = []  # (state number, frame) of every add_prompt call
        self.propagations = []  # (state number, start, n frames) of every propagate call

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self.n_init += 1
        return {
            "sam2_inference_states": [],
            "tracker_metadata": {},
            "feature_cache": {},
            "cached_frame_outputs": {},
            "n": self.n_init,
            "T": len(resource_path),
        }

    def _ids(self, state, objs):
        return np.array([k + 100 * state["n"] for k, _ in objs], dtype="int64")

    def add_prompt(self, state, frame_idx, text_str):
        self.prompts.append((state["n"], frame_idx))
        objs = self.scene(frame_idx)
        # the masks too, as SAM 3 returns them: the scale prober reduces them to their areas
        masks = np.stack([m for _, m in objs]) if objs else np.zeros((0, 1, 1), bool)
        return frame_idx, {
            "out_obj_ids": self._ids(state, objs),
            "out_binary_masks": masks,
        }

    def run_backbone_and_detection(self, *a, **k):
        """The hook `prepare_model` wraps on every model; the scripted calls never reach it."""
        raise AssertionError("not used by the fake")

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        n = min(max_frame_num_to_track, state["T"] - start_frame_idx)
        self.propagations.append((state["n"], start_frame_idx, n))

        def gen():
            for f in range(start_frame_idx, start_frame_idx + n):
                if f in self.lose_at:
                    self.lose_at.discard(f)
                    raise RuntimeError(
                        "No points are provided; please add points first"
                    )
                objs = self.scene(f)
                if not objs:
                    raise RuntimeError(
                        "No points are provided; please add points first"
                    )
                state["cached_frame_outputs"][f] = True
                yield (
                    f,
                    {
                        "out_obj_ids": self._ids(state, objs),
                        "out_binary_masks": np.stack([m for _, m in objs]),
                    },
                )

        return gen()


class ImageDemo(FakeDemo):
    """Stand-in predictor that "segments" the bright discs of the images it is given and keeps
    ids stable by the discs' left-to-right order."""

    def __init__(self, **kw):
        super().__init__(self._scene, **kw)
        self._pils = None

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self._pils = [np.asarray(p) for p in resource_path]
        return super().init_state(resource_path, offload_video_to_cpu)

    def _scene(self, f):
        bright = self._pils[f][..., 2] > 200
        lab, n = ndimage.label(bright)
        comps = [
            (ndimage.center_of_mass(lab == i)[1], lab == i) for i in range(1, n + 1)
        ]
        comps.sort(key=lambda c: c[0])
        return [(k + 1, m) for k, (_, m) in enumerate(comps)]


def disc(side: int, cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.ogrid[:side, :side]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def write_sequence(seq_dir: Path, frames: list, prefix: str = "t") -> None:
    """Write uint16 CTC-style frames `t000.tif`, ..."""
    import tifffile

    seq_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        tifffile.imwrite(seq_dir / f"{prefix}{i:03d}.tif", f.astype("uint16"))


def blob_frames(n=30, size=128, divide_at=None):
    """Bright discs on a dark background. Cell A sits left and moves right a little each frame.
    If `divide_at` is set, cell B (right) is replaced from that frame by two half-size
    daughters side by side, which is what a division looks like to a tracker that ends the
    mother and starts two new tracks."""
    frames = []
    for t in range(n):
        img = np.full((size, size), 100, "uint16")
        m = disc(size, 40, 30 + t * 0.5, 9)
        img[m] = 3000
        if divide_at is None or t < divide_at:
            img[disc(size, 90, 90, 10)] = 3000
        else:
            img[disc(size, 90, 82, 6)] = 3000
            img[disc(size, 90, 98, 6)] = 3000
        frames.append(img)
    return frames
