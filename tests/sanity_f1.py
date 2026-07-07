"""
Quick F1 sanity check for a trained CellSAM3 checkpoint.

Runs the REAL SAM3 model on a handful of validation samples and reports
instance-mask F1 @ IoU 0.5 -- the same metric as compute_validation_metrics.py,
just capped to N samples so it finishes in ~1 min. A healthy checkpoint should
land around ~0.8.

Reuses the canonical inference / matching helpers from
compute_validation_metrics.py so behaviour matches the full eval exactly.

Run inside the cellsam3 container:
    docker exec cellsam3 python /workspace/tests/sanity_f1.py \
        --checkpoint /workspace/checkpoints/tissuenet_256ep/best_epoch255.pt \
        --max-samples 25
"""

import sys
import argparse

import numpy as np
import torch

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace")

from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from dataset import CellSAM3Dataset
from compute_validation_metrics import (
    expand_query_embeddings,
    move_batch_to_device,
    match_by_mask_iou,
    downsample_mask,
)

BPE_PATH = "/workspace/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
NUM_QUERIES = 384
LOGIT_CLAMP = 10.0
DOWNSAMPLE = 288


def infer_bf16(model, datapoint, device, score_threshold, logit_clamp):
    """Forward in bf16; cast outputs to fp32 before numpy (numpy has no bf16)."""
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        batch = collate_fn_api(batch=[datapoint], dict_key="all",
                               with_seg_masks=True, repeats=0)["all"]
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        last = outputs[-1] if isinstance(outputs, list) else outputs

        pred_logits = last["pred_logits"][0].float()
        pred_boxes = last["pred_boxes"][0].float()
        if last.get("pred_masks") is None:
            return [], np.zeros((0, 4)), np.array([])
        pred_masks = last["pred_masks"][0].float()

    scores = pred_logits.clamp(-logit_clamp, logit_clamp).sigmoid().max(dim=-1)[0]
    keep = scores >= score_threshold
    if not keep.any():
        return [], np.zeros((0, 4)), np.array([])

    masks = (pred_masks[keep].clamp(-logit_clamp, logit_clamp).sigmoid() > 0.5).cpu().numpy()
    masks = [masks[i].astype(np.float32) for i in range(len(masks))]
    return masks, pred_boxes[keep].cpu().numpy(), scores[keep].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/workspace/checkpoints/tissuenet_256ep/best_epoch255.pt")
    ap.add_argument("--data-dir", default="/data1/cellsam/tissuenet_only")
    ap.add_argument("--max-samples", type=int, default=25)
    ap.add_argument("--score-threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  |  checkpoint: {args.checkpoint}")

    model = build_sam3_image_model(
        bpe_path=BPE_PATH, device=device, eval_mode=True,
        load_from_HF=False, enable_segmentation=True,
    )
    expand_query_embeddings(model, NUM_QUERIES, device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print(f"  epoch={ckpt.get('epoch', '?')}  step={ckpt.get('global_step', '?')}")

    ds = CellSAM3Dataset(
        data_dir=args.data_dir, split="val", text_prompt="wholecell",
        max_objects_per_image=256, min_mask_area=100, image_size=[1008, 1008],
        apply_augmentation=False, data_prefix="combined", use_label_types=True,
    )
    n = min(args.max_samples, len(ds))
    print(f"Evaluating {n} / {len(ds)} val samples\n")

    TP = FP = FN = 0
    ious = []
    for idx in range(n):
        dp = ds[idx]
        pred_masks, pred_boxes, pred_scores = infer_bf16(
            model, dp, device, args.score_threshold, LOGIT_CLAMP
        )

        objs = dp.images[0].objects
        gt_masks = [o.segment.float().cpu().numpy() for o in objs] if objs else []

        # Downsample both sides exactly as the full eval does.
        pm = [downsample_mask(m, DOWNSAMPLE) if max(m.shape) > DOWNSAMPLE else m for m in pred_masks]
        gm = [downsample_mask(m, DOWNSAMPLE) if max(m.shape) > DOWNSAMPLE else m for m in gt_masks]

        tp, fp, fn, matched_ious, _ = match_by_mask_iou(pm, gm, iou_threshold=0.5)
        TP += tp; FP += fp; FN += fn; ious += matched_ious
        f1_i = 2 * tp / max(2 * tp + fp + fn, 1)
        print(f"  [{idx:3d}] gt={len(gm):3d} pred={len(pm):3d}  tp={tp:3d} fp={fp:3d} fn={fn:3d}  f1={f1_i:.3f}")

    precision = TP / max(TP + FP, 1)
    recall = TP / max(TP + FN, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    print("\n" + "=" * 50)
    print(f"  micro F1@0.5 : {f1:.4f}")
    print(f"  precision    : {precision:.4f}")
    print(f"  recall       : {recall:.4f}")
    print(f"  mean IoU     : {np.mean(ious) if ious else 0.0:.4f}  (matched)")
    print(f"  TP/FP/FN     : {TP}/{FP}/{FN}")
    print("=" * 50)


if __name__ == "__main__":
    main()
