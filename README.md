# CellSAM3 (latest model, inference)

CellSAM3 is SAM 3 fine-tuned for cell segmentation and tracking in microscopy images.
This branch (`deploy-latest-model`) contains inference code for the latest model only.
The `public-release` branch is the full package: napari plugin, server and training.

## Quickstart

```bash
# Install torch for your CUDA first, then SAM 3 at commit 9f22cb9 (see docs/DEPLOYMENT.md).
pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-latest-model"
```

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc

model  = cellsam3.load_model("soup_15_34.pt")
labels = cellsam3.segment(model, image, cell_diameter=30)          # (H, W) int32

demo   = load_video_model(detector="ckpt_final_step03500.pt", backbone="soup_15_34.pt",
                          tracker="sam3.1_multiplex.pt")
result = track_video(demo, frames, preset="Fluo-N2DL-HeLa")         # result.labels: (T, H, W)
write_ctc(result, "01_RES")
```

The weights are not in this repository. Run `cellsam3 manifest` to see the files and checksums.

## Documentation

Read [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the install steps, the weights, the Python API,
the CLI (`cellsam3 segment|track|manifest`) and the verification status.
