"""
Does inference-time tile+resize help on the dense, low-F1 images?

The training data was built (cellsam-data-utils/build_tiled_dataset_v3.py) by
splitting any image with >256 cells into a grid and resizing each tile back to
1008x1008. This applies that SAME transform at inference to the dense outliers:

    baseline : run model on the whole 1008x1008 image            (F1 vs GT)
    tiled    : split image+GT into GxG, resize each to 1008x1008,
               run model per tile, accumulate TP/FP/FN over tiles (F1 vs GT)

Same metric both ways (downsample 288, mask-IoU Hungarian @0.5) so it's
apples-to-apples. Magnifying each tile makes small cells larger, which is the
regime the model was trained on -- the hypothesis is that helps on crowded
images.

Run inside the container:
    docker exec cellsam3 python /workspace/tests/tiled_inference_experiment.py \
        --checkpoint /workspace/checkpoints/tissuenet_256ep/best_epoch255.pt \
        --indices 16 17 19 20 21 --grid 2
"""

import sys
import argparse

import numpy as np
import cv2
import torch

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace")

from sam3.model_builder import build_sam3_image_model
from sam3.train.data.sam3_image_dataset import (
    Datapoint, FindQueryLoaded, Image, Object, InferenceMetadata,
)
from dataset import CellSAM3Dataset
from compute_validation_metrics import (
    expand_query_embeddings, match_by_mask_iou, downsample_mask,
)
from sanity_f1 import infer_bf16, BPE_PATH, NUM_QUERIES, LOGIT_CLAMP, DOWNSAMPLE

TARGET = 1008


def build_datapoint(ds, image_chw01, mask_hw, text_prompt):
    """Build a SAM3 Datapoint from a CHW float[0,1] image + instance mask."""
    img = torch.from_numpy(image_chw01.astype(np.float32))
    img = (img - ds.norm_mean) / ds.norm_std
    objs = []
    for li, (bbox, bmask, _) in enumerate(ds.extract_bboxes_and_masks(mask_hw)):
        objs.append(Object(bbox=torch.from_numpy(bbox), area=float(bmask.sum()),
                           segment=torch.from_numpy(bmask), object_id=li,
                           frame_index=0, is_crowd=False))
    H, W = img.shape[1:]
    image = Image(data=img, objects=objs, size=(H, W))
    fq = FindQueryLoaded(
        query_text=text_prompt, image_id=0,
        object_ids_output=list(range(len(objs))), is_exhaustive=True,
        inference_metadata=InferenceMetadata(
            coco_image_id=0, original_image_id=0, original_category_id=1,
            original_size=(H, W), object_id=-1, frame_index=0),
    )
    return Datapoint(find_queries=[fq], images=[image])


def grid_tiles(image_chw01, mask_hw, g):
    """Split into g x g, resize each tile to TARGET (v3-style)."""
    _, H, W = image_chw01.shape
    th, tw = H // g, W // g
    out = []
    for r in range(g):
        for c in range(g):
            y1, y2, x1, x2 = r * th, (r + 1) * th, c * tw, (c + 1) * tw
            it = image_chw01[:, y1:y2, x1:x2]
            mt = mask_hw[y1:y2, x1:x2]
            img_r = np.stack([cv2.resize(it[ch], (TARGET, TARGET), interpolation=cv2.INTER_LINEAR)
                              for ch in range(3)], axis=0)
            mask_r = cv2.resize(mt.astype(np.float32), (TARGET, TARGET),
                                interpolation=cv2.INTER_NEAREST).astype(mask_hw.dtype)
            # relabel contiguous
            new = np.zeros_like(mask_r)
            for nid, old in enumerate([v for v in np.unique(mask_r) if v > 0], start=1):
                new[mask_r == old] = nid
            out.append((img_r, new))
    return out


def score(pred_masks, gt_masks):
    pm = [downsample_mask(m, DOWNSAMPLE) if max(m.shape) > DOWNSAMPLE else m for m in pred_masks]
    gm = [downsample_mask(m, DOWNSAMPLE) if max(m.shape) > DOWNSAMPLE else m for m in gt_masks]
    tp, fp, fn, ious, _ = match_by_mask_iou(pm, gm, 0.5)
    return tp, fp, fn, ious


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/workspace/checkpoints/tissuenet_256ep/best_epoch255.pt")
    ap.add_argument("--data-dir", default="/data1/cellsam/tissuenet_only")
    ap.add_argument("--indices", type=int, nargs="+", default=[16, 17, 19, 20, 21])
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--score-threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(bpe_path=BPE_PATH, device=device, eval_mode=True,
                                   load_from_HF=False, enable_segmentation=True)
    expand_query_embeddings(model, NUM_QUERIES, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.eval()

    ds = CellSAM3Dataset(data_dir=args.data_dir, split="val", text_prompt="wholecell",
                         max_objects_per_image=256, min_mask_area=100, image_size=[1008, 1008],
                         apply_augmentation=False, data_prefix="combined", use_label_types=True)

    print(f"\ngrid={args.grid}x{args.grid}   checkpoint={args.checkpoint.split('/')[-1]}\n")
    print(f"{'idx':>4} {'prompt':>10} | {'base gt/pred':>13} {'base F1':>8} | "
          f"{'tile gt/pred':>13} {'tile F1':>8} | {'delta':>7}")
    print("-" * 78)

    agg = {"b": [0, 0, 0], "t": [0, 0, 0]}
    for idx in args.indices:
        prompt = str(ds.label_types[idx]) if ds.label_types is not None else "wholecell"

        # --- baseline: whole image ---
        dp = ds[idx]
        bpm, _, _ = infer_bf16(model, dp, device, args.score_threshold, LOGIT_CLAMP)
        bgm = [o.segment.float().cpu().numpy() for o in dp.images[0].objects]
        btp, bfp, bfn, _ = score(bpm, bgm)

        # --- tiled: split + resize ---
        img01 = np.asarray(ds.images[idx]).astype(np.float32)
        if img01.max() > 1:
            img01 /= 255.0
        mask = np.asarray(ds.masks[idx])
        ttp = tfp = tfn = 0
        tpred = 0
        for img_r, mask_r in grid_tiles(img01, mask, args.grid):
            tdp = build_datapoint(ds, img_r, mask_r, prompt)
            tpm, _, _ = infer_bf16(model, tdp, device, args.score_threshold, LOGIT_CLAMP)
            tgm = [o.segment.float().cpu().numpy() for o in tdp.images[0].objects]
            tp, fp, fn, _ = score(tpm, tgm)
            ttp += tp; tfp += fp; tfn += fn; tpred += len(tpm)

        for k, v in [("b", (btp, bfp, bfn)), ("t", (ttp, tfp, tfn))]:
            for i in range(3):
                agg[k][i] += v[i]

        bf1, tf1 = f1(btp, bfp, bfn), f1(ttp, tfp, tfn)
        print(f"{idx:>4} {prompt:>10} | {f'{btp+bfn}/{len(bpm)}':>13} {bf1:>8.3f} | "
              f"{f'{ttp+tfn}/{tpred}':>13} {tf1:>8.3f} | {tf1-bf1:>+7.3f}")

    print("-" * 78)
    bf1 = f1(*agg["b"]); tf1 = f1(*agg["t"])
    print(f"{'MICRO':>4} {'':>10} | {'':>13} {bf1:>8.3f} | {'':>13} {tf1:>8.3f} | {tf1-bf1:>+7.3f}")
    print(f"\n  baseline TP/FP/FN: {agg['b']}")
    print(f"  tiled    TP/FP/FN: {agg['t']}")


if __name__ == "__main__":
    main()
