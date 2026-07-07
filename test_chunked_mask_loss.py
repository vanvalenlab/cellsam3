"""
Gate for the chunked dense mask loss in CellSAM3Masks.

Proves the object-chunked focal/dice computation is numerically identical to:
  1. the same loss computed in a single chunk, and
  2. SAM3's stock Masks.get_loss (the unchunked dense reference),
on synthetic matched predictions/targets. Chunking only splits the object
dimension of two per-object, num_boxes-normalized reductions, so it must match.

Run in container (GPU, with ptxas fix for the Triton focal kernel):
  apptainer exec --nv --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
    --env TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    --env TRITON_CACHE_DIR=/tmp/triton --env XDG_CACHE_HOME=/tmp/xdg \
    cellsam3_b300.sif python test_chunked_mask_loss.py
"""
import torch

from loss import CellSAM3Masks
from sam3.train.loss.loss_fns import Masks

torch.manual_seed(0)
dev = "cuda"

B, Q, h, w = 2, 8, 16, 16     # pred batch/queries/native mask res
H, W = 64, 64                 # GT (target) mask res
M = 6                         # matched objects

pred = torch.randn(B, Q, h, w, device=dev)
bidx = torch.tensor([0, 0, 0, 1, 1, 1], device=dev)
qidx = torch.tensor([1, 3, 5, 0, 2, 4], device=dev)
indices = (bidx, qidx, None)
gt = (torch.rand(M, H, W, device=dev) > 0.5).float()
valid = torch.ones(M, dtype=torch.bool, device=dev)
num_boxes = float(M)

outputs = {"pred_masks": pred}
targets = {"masks": gt, "is_valid_mask": valid}
wd = {"loss_mask": 1.0, "loss_dice": 1.0}

ref = Masks(weight_dict=wd, focal_alpha=0.25, focal_gamma=2.0)
ours = CellSAM3Masks(weight_dict=wd, focal_alpha=0.25, focal_gamma=2.0)

l_ref = ref.get_loss(outputs, targets, indices, num_boxes)

ours.mask_chunk_max_elements = 10 ** 12          # one chunk
l_one = ours.get_loss(outputs, targets, indices, num_boxes)

ours.mask_chunk_max_elements = 2 * H * W         # force ceil(6/2)=3 chunks
l_many = ours.get_loss(outputs, targets, indices, num_boxes)

ok = True
print("=" * 60)
for k in ("loss_mask", "loss_dice"):
    a, b, c = l_ref[k].item(), l_one[k].item(), l_many[k].item()
    d = max(abs(b - a), abs(c - a), abs(c - b))
    status = "PASS" if d < 1e-4 else "FAIL"
    ok = ok and d < 1e-4
    print(f"{k:10s} ref={a:.6f} one_chunk={b:.6f} many_chunk={c:.6f} "
          f"maxdiff={d:.2e} -> {status}")
print("=" * 60)
if not ok:
    raise SystemExit("chunked mask loss does NOT match reference")
print("Chunked mask loss gate passed (chunked == single == SAM3 reference).")
