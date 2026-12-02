"""The bounded mask postprocessor must preserve score order and every mask pixel."""

import weakref

import numpy as np
import pytest

from cellsam3 import model


@pytest.mark.parametrize("output_hw", [(4, 5), (7, 9)])
@pytest.mark.parametrize("score_threshold", [0.0, 0.6, 1.0])
def test_dense_mask_chunks_match_full_stack(monkeypatch, output_hw, score_threshold):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    # More queries than one chunk, ties, non-finite logits and mixed precision.
    generator = torch.Generator().manual_seed(81)
    cl = torch.randn((1, 39, 2), generator=generator).bfloat16()
    cl[:, 1:5] = cl[:, :1].clone()
    cl[0, 6] = float("nan")
    ml = torch.randn((1, 39, 4, 5), generator=generator).bfloat16()
    ml[0, 3, 0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    scores = torch.nan_to_num(cl[0].float(), nan=-10, posinf=10, neginf=-10)
    scores = scores.clamp(-10, 10).sigmoid().max(dim=-1)[0]
    keep = torch.nonzero(scores >= score_threshold).flatten()
    keep = keep[torch.argsort(scores[keep], descending=True)]
    expected = torch.nan_to_num(ml[0, keep].float(), nan=0.0).clamp(-10, 10)
    if expected.numel() and output_hw != (4, 5):
        expected = F.interpolate(
            expected[None], size=output_hw, mode="bilinear", align_corners=False
        )[0]
    expected_masks = (expected.sigmoid() > 0.57).numpy().reshape(-1, *output_hw)

    interpolate = F.interpolate

    def bounded_interpolate(tensor, *args, **kwargs):
        assert tensor.shape[1] <= model._MASK_BATCH_SIZE
        return interpolate(tensor, *args, **kwargs)

    monkeypatch.setattr(F, "interpolate", bounded_interpolate)

    previous_logits = []

    def forward(*_):
        assert all(ref() is None for ref in previous_logits)
        pair = cl.clone(), ml.clone()
        previous_logits[:] = [weakref.ref(t) for t in pair]
        return pair

    monkeypatch.setattr(model, "_run_model", forward)
    images = torch.zeros((2, 3, *output_hw))
    for masks, tile_scores in model.make_predict_fn(
        None, "cpu", score_threshold=score_threshold, mask_threshold=0.57
    )(images, "wholecell"):
        np.testing.assert_array_equal(masks, expected_masks)
        np.testing.assert_array_equal(tile_scores, scores[keep].numpy())
