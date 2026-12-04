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


def _bright_components(img):
    return ndimage.label(img[..., 2] > 200)[0]


class PointDemo(ImageDemo):
    """Stand-in predictor for point prompts that reads the masks from the images it is given,
    so reversed frame lists and segments need no frame bookkeeping.

    A click on frame f makes the object's mask there the bright disc under its first positive
    point. Propagation follows each clicked object to the disc that overlaps its previous mask
    most; an object with no such disc is lost, and stays lost up to its next clicked frame in
    the state. As in SAM 3.1, a frame with no entry in `state["cached_frame_outputs"]` returns
    no masks. Text prompts behave as in `ImageDemo`; `lose_at` holds frames of the state, as
    in `FakeDemo`.

    `clicks` records `(state number, frame, obj_id, points, labels)` per point call,
    `cache_sizes` records `(state number, cache entries, state frames)` per point call, and
    `states` keeps every state.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.clicks = []
        self.cache_sizes = []
        self.states = []

    def init_state(self, resource_path, offload_video_to_cpu=False):
        st = super().init_state(resource_path, offload_video_to_cpu)
        st["images"] = self._pils
        st["objs"] = {}  # obj_id -> {clicked frame: mask}
        self.states.append(st)
        return st

    def _out(self, state, f, masks):
        """The output of frame `f`: the non-empty masks, none on a frame without a cache entry."""
        h, w = state["images"][f].shape[:2]
        keep = sorted(o for o, m in masks.items() if m.any())
        if f not in state["cached_frame_outputs"] or not keep:
            return {
                "out_obj_ids": np.zeros(0, "int64"),
                "out_binary_masks": np.zeros((0, h, w), bool),
            }
        state["cached_frame_outputs"][f] = {o: masks[o] for o in keep}
        return {
            "out_obj_ids": np.array(keep, "int64"),
            "out_binary_masks": np.stack([masks[o] for o in keep]),
        }

    def add_prompt(
        self,
        state,
        frame_idx,
        text_str=None,
        points=None,
        point_labels=None,
        obj_id=None,
        **kw,
    ):
        if points is None:
            return super().add_prompt(state, frame_idx, text_str)
        pts = np.asarray(points, "float64").reshape(-1, 2)
        lab = np.asarray(point_labels).ravel()
        self.clicks.append((state["n"], frame_idx, obj_id, pts, lab))
        self.cache_sizes.append(
            (state["n"], len(state["cached_frame_outputs"]), state["T"])
        )
        img = state["images"][frame_idx]
        h, w = img.shape[:2]
        mask = np.zeros((h, w), bool)
        pos = pts[lab == 1]
        if len(pos):
            x, y = pos[0]
            comps = _bright_components(img)
            k = comps[
                min(h - 1, max(0, int(round(y * h)))),
                min(w - 1, max(0, int(round(x * w)))),
            ]
            if k:
                mask = comps == k
        state["objs"].setdefault(obj_id, {})[frame_idx] = mask
        known = {o: c[frame_idx] for o, c in state["objs"].items() if frame_idx in c}
        return frame_idx, self._out(state, frame_idx, known)

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        if not state["objs"]:
            return super().propagate_in_video(
                state, start_frame_idx, max_frame_num_to_track
            )
        n = min(max_frame_num_to_track, state["T"] - start_frame_idx)
        self.propagations.append((state["n"], start_frame_idx, n))

        def gen():
            prev = {}
            for f in range(start_frame_idx, start_frame_idx + n):
                if f in self.lose_at:
                    self.lose_at.discard(f)
                    raise RuntimeError(
                        "No points are provided; please add points first"
                    )
                comps = _bright_components(state["images"][f])
                cur = {}
                for o, anchors in sorted(state["objs"].items()):
                    if f in anchors:
                        cur[o] = anchors[f]
                    elif o in prev:
                        k, c = np.unique(
                            comps[prev[o] & (comps > 0)], return_counts=True
                        )
                        if len(k):
                            cur[o] = comps == k[np.argmax(c)]
                cur = {o: m for o, m in cur.items() if m.any()}
                prev = cur
                yield f, self._out(state, f, cur)

        return gen()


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
