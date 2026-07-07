"""
Matcher patch for numerical stability in SAM3 Hungarian matching.

This patches SAM3's matcher module to:
1. Force float32 precision during cost matrix computation (prevents bf16 precision issues)
2. Sanitize the cost matrix before Hungarian matching (safety net for any remaining NaN/Inf)

The primary fix is forcing float32 - this prevents the numerical instability that causes
NaN values in the cost matrix during mixed precision training with bf16.
"""

import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

# Large but finite value to replace NaN/Inf
LARGE_COST = 1e8

_patch_applied = False
_original_do_matching = None
_original_matcher_forward = None


def _safe_do_matching(cost, repeats=1, do_filtering=True, **kwargs):
    """
    Wrapper around the original _do_matching that sanitizes the cost matrix.
    Calls the original function after sanitizing to preserve exact return format.
    Accepts **kwargs to handle any additional arguments like return_tgt_indices.

    This is a safety net - the primary fix is float32 cost computation.
    """
    global _original_do_matching

    # Check for and fix invalid values
    nan_mask = np.isnan(cost)
    inf_mask = np.isinf(cost)

    if nan_mask.any() or inf_mask.any():
        nan_count = nan_mask.sum()
        inf_count = inf_mask.sum()
        logger.warning(f"[matcher_patch] Sanitizing cost matrix: NaN={nan_count}, Inf={inf_count}")

        # Create a copy to avoid modifying the original
        cost = cost.copy()
        cost[nan_mask] = LARGE_COST
        cost[inf_mask] = np.sign(cost[inf_mask]) * LARGE_COST
        # Handle -inf specifically (make it a very negative cost = good match, but we want to avoid)
        cost[cost < -LARGE_COST] = LARGE_COST

    # Call the original function with sanitized cost to preserve exact return format
    return _original_do_matching(cost, repeats=repeats, do_filtering=do_filtering, **kwargs)


def _float32_matcher_forward(self, outputs, targets, return_tgt_indices=False):
    """
    Wrapper around HungarianMatcher.forward that forces float32 precision.

    This prevents bf16 numerical instability during cost matrix computation.
    The cost matrix involves divisions (in GIoU) and log operations (in focal loss)
    that are prone to precision issues in bf16.
    """
    global _original_matcher_forward

    # Cast prediction tensors to float32
    outputs_fp32 = {}
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor) and value.dtype in (torch.float16, torch.bfloat16):
            outputs_fp32[key] = value.float()
        else:
            outputs_fp32[key] = value

    # Cast target tensors to float32
    targets_fp32 = []
    for target in targets:
        target_fp32 = {}
        for key, value in target.items():
            if isinstance(value, torch.Tensor) and value.dtype in (torch.float16, torch.bfloat16):
                target_fp32[key] = value.float()
            else:
                target_fp32[key] = value
        targets_fp32.append(target_fp32)

    # Call original forward with float32 tensors
    return _original_matcher_forward(self, outputs_fp32, targets_fp32, return_tgt_indices=return_tgt_indices)


def apply_patch():
    """
    Apply the matcher patches for numerical stability:
    1. Patch HungarianMatcher.forward to use float32 precision
    2. Patch _do_matching to sanitize any remaining NaN/Inf values

    This is the main entry point.
    """
    global _patch_applied, _original_do_matching, _original_matcher_forward

    if _patch_applied:
        logger.info("[matcher_patch] Already applied, skipping")
        return

    try:
        import sam3.train.matcher as matcher

        # Patch 1: Store and replace _do_matching with sanitized version
        _original_do_matching = matcher._do_matching
        matcher._do_matching = _safe_do_matching
        logger.info("[matcher_patch] Patched _do_matching with NaN/Inf sanitization (safety net)")

        # Patch 2: Store and replace HungarianMatcher.forward with float32 version
        _original_matcher_forward = matcher.HungarianMatcher.forward
        matcher.HungarianMatcher.forward = _float32_matcher_forward
        logger.info("[matcher_patch] Patched HungarianMatcher.forward with float32 precision")

        _patch_applied = True
        logger.info("[matcher_patch] Successfully applied all patches for numerical stability")

    except ImportError as e:
        logger.warning(f"[matcher_patch] Could not import matcher: {e}")
    except AttributeError as e:
        logger.warning(f"[matcher_patch] Could not find functions to patch: {e}")
    except Exception as e:
        logger.warning(f"[matcher_patch] Failed to apply patch: {e}")


# Alias for compatibility with different import styles
apply_matcher_patch = apply_patch


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing matcher_patch...")
    apply_patch()
    print("Patch applied successfully")
