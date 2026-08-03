# Tutorial 01 — Quickstart

Segment cells in a single microscopy image and visualize the result.

## Prerequisites

- CellSAM3 installed (see the [README](../../README.md#install)).
- The flagship weights downloaded to `cellsam3_flagship.pt`, or `$CELLSAM3_WEIGHTS` set.
- An NVIDIA GPU is fastest. Apple Silicon works via `device="mps"` (see
  [apple-silicon.md](../apple-silicon.md)); `device="cpu"` works but is slow.

## 1. Load the model

```python
from cellsam3 import get_model

model = get_model()                       # resolves the weights, picks the best device
```

or, if you already have a checkpoint path and want to name the device yourself:

```python
from cellsam3 import load_model

model = load_model("cellsam3_flagship.pt", device="cuda")   # or "mps", "cpu", or None
```

`load_model` builds the SAM 3 backbone, expands the decoder query bank to the
flagship's 384 queries, and loads the fine-tuned weights. Do this once and reuse
`model` across images.

## 2. Read an image

CellSAM3 accepts `(H, W)` grayscale or `(H, W, C)` multi-channel images. Channels
follow the training layout `[0]=empty, [1]=nuclear, [2]=whole-cell`; a 1- or
2-channel image is placed into that layout automatically, so you usually don't
have to think about it.

```python
from skimage.io import imread

image = imread("my_image.tif")
print(image.shape, image.dtype)
```

## 3. Segment

Pick a text prompt — `"wholecell"` or `"nuclear"`:

```python
from cellsam3 import segment

labels = segment(model, image, text_prompt="wholecell")
print(f"found {labels.max()} cells")
```

`labels` is an `(H, W)` `int32` array: `0` is background and each cell has a
unique id `1..N`.

### Cell size matters

The model was trained with cells scale-normalized to ~80 px. If your cells are
much larger or smaller, tell it the approximate diameter (in pixels) so it can
rescale the way it expects — this is the single biggest quality lever:

```python
labels = segment(model, image, text_prompt="wholecell", cell_diameter=40)
```

## 4. Visualize

```python
import matplotlib.pyplot as plt
from skimage.color import label2rgb

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
ax1.imshow(image, cmap="gray"); ax1.set_title("input"); ax1.axis("off")
ax2.imshow(label2rgb(labels, bg_label=0)); ax2.set_title(f"{labels.max()} cells"); ax2.axis("off")
plt.tight_layout(); plt.show()
```

## 5. Use the masks

`labels` is a standard instance-label image — feed it straight into
`scikit-image`'s `regionprops` for measurements:

```python
from skimage.measure import regionprops_table
import pandas as pd

props = pd.DataFrame(regionprops_table(
    labels, intensity_image=image,
    properties=["label", "area", "centroid", "eccentricity"],
))
print(props.head())
```

## Next

For images too large for a single tile, see
[Tutorial 02 — Large images & tiling](02_large_images.md).
