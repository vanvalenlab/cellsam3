# Where this repository sits, and what it shares with the training repo

Read this before changing anything under `cellsam3/training/`, `cellsam3/tiling/` or
`cellsam3/video/`. **Most of the code in those directories also exists in a second repository**,
and neither copy knows about the other. Editing one and not the other is the single easiest way
to do invisible damage here.

## The three names, and which is real

| name | what it actually is | status |
|---|---|---|
| `vanvalenlab/cellsam3`, branch **`public-release`** | **This checkout.** Its tracking remote is `upstream`, NOT `origin` — see below. | ✅ real, current |
| `vanvalenlab/cellsam3-training`, branch **`cleanroom-ctc-tracking`** | The research repo. A **different GitHub repository**. | ✅ real, active daily |
| `vanvalenlab/cellsam3-public` | The intended public home. | ⚠️ **EMPTY** — one commit, one `README.md` |

### ⚠️ This checkout has two remotes and pushes to the NON-default one

```
origin    https://github.com/vanvalenlab/cellsam3-training.git   <- NOT where this branch lives
upstream  https://github.com/vanvalenlab/cellsam3.git            <- public-release lives HERE
```

`public-release` exists **only on `upstream`**; `git ls-remote --heads origin public-release`
returns nothing. The branch is configured to track `upstream/public-release`, so a bare
`git push` works — but `git push origin public-release` would silently CREATE a new branch on
the wrong repository. Always name the remote:

```bash
git push upstream public-release
```

Verified 2026-08-21. Branches actually present:

| remote | branches |
|---|---|
| `vanvalenlab/cellsam3-training` | `cleanroom-ctc-tracking`, `main`, `master`, `cleanup-production-layout` |
| `vanvalenlab/cellsam3` | `public-release` (this), `b300-cluster` (the frozen ancestor checkout), `sam3.1-upgrade` |

Note the consequence: **this branch shares a remote with the FROZEN ancestor repo**
(`cellsam3/`, branch `b300-cluster`), not with the research repo. The top-level `CLAUDE.md`
stated the opposite for some time; it has been corrected.

> ⚠️ **`cellsam3-public` is an empty placeholder.** `README.md`, `docs/server.md`,
> `docs/training.md`, `pyproject.toml` and `CITATION.cff` all tell the reader to
> `pip install git+https://github.com/vanvalenlab/cellsam3-public.git`. **That install fails
> today** — the repo contains no package. Those URLs describe where this code is *going*, not
> where it is. They are correct to leave in place for the public cut, but do not hand them to a
> collaborator as working instructions; point them at this checkout instead. This repo is
> marked pre-release in `README.md` for the same reason.

> ⚠️ **Push explicitly, and name the remote.** This checkout carries an `origin` that is a
> *different repository* from the one this branch lives on. `git push upstream public-release`
> is the correct command; never `git push --all`, and never force-push a branch you are not on.

## Two copies of the same code

This repository is a **pruned, renamed copy** of the research repo's training code, not a
submodule or a package dependency of it. Nothing keeps the two in sync automatically; the copy
was made by hand and has drifted since.

The small diffs are almost entirely **mechanical import rewrites** — the research repo imports
flat module names (`from data.augment import ...`) because it runs with the repo root on
`PYTHONPATH`; here the same file imports `from cellsam3.training.data.augment import ...`
because it is an installed package. The large diffs are real divergence.

| file here (`cellsam3-release`) | counterpart in `cellsam3-training` | state |
|---|---|---|
| `cellsam3/model.py` | `sam3_lt/model.py` | **1037** differing lines |
| `cellsam3/training/accelerate_trainer.py` | `accelerate_trainer.py` | **697** differing lines |
| `cellsam3/video/scale.py` | `cleanroom/scale.py` | **551** differing lines |
| `cellsam3/training/data/scaleinv.py` | `data/scaleinv.py` | **354** differing lines |
| `cellsam3/training/metrics.py` | `metrics.py` | **328** differing lines |
| `cellsam3/training/train.py` | `scripts/train.py` | **271** differing lines |
| `cellsam3/training/patches/registry.py` | `patches/registry.py` | **248** differing lines |
| `cellsam3/video/frames.py` | `benchmarks/ctc/frames.py` | **128** differing lines |
| `cellsam3/training/patches/perf_bundle.py` | `patches/perf_bundle.py` | **110** differing lines |
| `cellsam3/tiling/halo_tiled_predictor.py` | `inference/halo_tiled_predictor.py` | **81** differing lines |
| `cellsam3/training/data/augment.py` | `data/augment.py` | **34** differing lines |
| `cellsam3/training/data/crop.py` | `data/crop.py` | **28** differing lines |
| `cellsam3/training/patches/mxfp8_patch.py` | `experiments/E0.0_mxfp8/mxfp8_patch.py` | **25** differing lines |
| `cellsam3/training/patches/fa3_patch.py` | `patches/fa3_patch.py` | **16** differing lines |
| `cellsam3/training/patches/b300_patch.py` | `patches/b300_patch.py` | **9** differing lines |
| `cellsam3/training/loss.py` | `loss.py` | **7** differing lines |
| `cellsam3/training/data/zarr.py` | `data/zarr.py` | **4** differing lines |
| `cellsam3/tiling/tiled_predictor.py` | `inference/tiled_predictor.py` | **4** differing lines |
| `cellsam3/training/data/flat_npy.py` | `data/flat_npy.py` | **2** differing lines |
| `cellsam3/training/patches/freeze_language_patch.py` | `patches/freeze_language_patch.py` | **2** differing lines |
| `cellsam3/tiling/stitcher.py` | `inference/stitcher.py` | **2** differing lines |
| `cellsam3/tiling/tile_generator.py` | `inference/tile_generator.py` | **2** differing lines |
| `cellsam3/training/data/collate.py` | `data/collate.py` | identical |
| `cellsam3/training/data/objects.py` | `data/objects.py` | identical |
| `cellsam3/training/patches/mask_chunk_patch.py` | `experiments/E0.0_mxfp8/mask_chunk_patch.py` | identical |

Everything else in `cellsam3/` has **no counterpart** in the research repo and is safe to change
here without looking elsewhere — that is the whole inference surface a user touches:
`_device.py`, `_weights.py`, `_wire.py`, `cli.py`, `client.py`, `server.py`,
`napari_plugin/_widget.py`, `video/{predictor,tracker,windows,stitching}.py`,
`training/evaluate.py`, and everything in `scripts/`.

## Which side wins

- **Research results, training recipes, the numbers** — the research repo. Its
  `cleanroom/STATE.md` is authoritative and this repo does not attempt to restate it.
- **The installable package: packaging, the public API, the CLI, the server, napari** — here.
  The research repo has no equivalent and should not grow one.
- **A shared file** (the table above) — whichever side you changed. There is no merge tooling:
  if you fix a bug in `data/crop.py`, port it by hand and say so in the commit message on both
  sides. Check the table first; a file listed as *identical* must stay identical.

## A change that spans both

1. Make it in the research repo, where it can be trained and benchmarked.
2. Port it here, rewriting imports to package paths.
3. `diff` the pair and confirm the only remaining differences are the ones you intended.
4. Run this repo's checks (see `docs/DEVELOPING.md`).

Do not `git merge` or `git cherry-pick` between the two branches. Their histories diverged long
ago (27 commits here are not in the research branch, and the research branch has hundreds not
here), so git's rename detection produces nonsense across the `data/` → `cellsam3/training/data/`
move.
