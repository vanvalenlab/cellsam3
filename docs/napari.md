# napari plugin

```bash
pip install -e ".[napari]"
cellsam3 napari                 # or: cellsam3 napari path/to/image.tif
```

Or launch napari normally and pick **Plugins → CellSAM3**.

## Workflow

1. **Load a model.** Leave *Weights* blank to use `$CELLSAM3_WEIGHTS` / the default, or paste
   a path, an `hf://owner/repo/file.pt`, or a URL. Press **Load model**. The first load
   downloads ~5 GB and takes a while; subsequent loads hit the cache. Run
   `cellsam3 download` beforehand if you'd rather not do it inside the GUI.
2. **Drag in an image or video.** napari opens most microscopy formats. `(H,W)`, `(H,W,C)`,
   `(T,H,W)` and `(T,H,W,C)` all work.
3. **Map your channels** (multi-channel input only — see below).
4. **Set the prompt and cell diameter.**
5. **Segment.** Output arrives as a Labels layer named `<source> [<prompt>]`. Re-running with
   different settings overwrites that layer rather than piling up new ones.

## Controls that change the answer

**Cell diameter.** The largest single accuracy factor. The model was trained with cells
normalized to ~80 px; if your cells are 20 px or 200 px across, the default (no rescale)
leaves the model working at a scale it barely saw. Estimate it from the image — napari's
ruler or just eyeballing a few cells is enough — and put it in. `0` means no rescale.

**Channel selectors.** The model reads `[0]=empty, [1]=nuclear, [2]=whole-cell`. For a
multi-channel image, say which of your channels is the nuclear stain and which is the
whole-cell/membrane stain. Selectors are hidden for single-channel input, where placement is
unambiguous.

The failure this prevents is quiet: an unmapped 2-channel image gets its channels dropped
into slots 1 and 2 in file order, so a membrane-then-nuclear file is read exactly backwards.
Predictions still come out; they're just worse, in a way that looks like a mediocre model.

**Training-matched preprocessing.** On by default: per-channel min-max + CLAHE, reproducing
what `cellsam-data-utils` did to build the corpus. Turn it off only if your image already had
an equivalent normalization. **Apply CLAHE** separately turns off just the equalization step —
correct for input that is already locally equalized, e.g. TissueNet.

**Score threshold / NMS IoU.** `0.6` and `0.8` are the shipped defaults and reproduce the
published numbers. Lower the threshold to recover faint cells at the cost of false positives.

**Device.** `cuda`, `mps` or `cpu`, whichever this machine has, best first. It matches what
the CLI would pick — a viewer that defaulted differently from `cellsam3 segment` would look
like the same image giving two answers. See [apple-silicon.md](apple-silicon.md) for what MPS
costs.

## Clicks and boxes

The **Interactive** section prompts SAM 3's click/box branch instead of a text prompt — "this
cell, here" rather than "find every cell".

1. **Add prompt layers.** Creates a Points layer and a Shapes layer bound to the current image.
2. Click cells (Points), or drag rectangles around them (Shapes). One click = one cell.
3. **Segment prompts.**

The image is embedded once, on the first prompt, and reused: embedding is ~1 s and answering a
prompt against a live embedding is milliseconds, so clicking stays interactive. It works over
the [client/server split](server.md) too — only the coordinates cross the network after the
first call.

Negative clicks (label 0) subtract from a mask rather than adding a cell, but only within a
group; see `point_groups` in `InteractiveSession`.

## Videos

A `(T,H,W)` stack shows a **Segment all frames** checkbox. Leave it on to process the whole
movie (progress bar, cancellable); turn it off to segment only the frame in view — useful for
finding good parameters before committing to a long run.

Each frame is segmented independently. Label IDs are *not* consistent across frames: cell 5 in
frame 0 and cell 5 in frame 1 are unrelated. Linking identities over time is tracking, which
this widget does not do.

## Comparing checkpoints

The weights field can be changed and **Load model** pressed again without restarting napari.
To compare two checkpoints on the same image: segment, rename the resulting Labels layer,
load the other checkpoint, segment again. You'll have both label layers over one image and can
toggle between them.

Reloading swaps the model in place, so only one is resident at a time — the checkpoint you
aren't looking at is not sitting on the GPU.

## Performance

Inference runs on a worker thread; the viewer stays responsive and **Cancel** works mid-run.

Rough shape of the cost: one 1008×1008 tile is a fraction of a second on a modern GPU, and a
large image costs roughly (tiles × that), so a 4k×4k frame is order-seconds and a 100-frame
movie is order-minutes. On CPU everything is far slower — usable for a single frame, not for
a movie.

Model load dominates on first use: a ~5 GB fp32 checkpoint takes tens of seconds off local
disk, longer over NFS.
