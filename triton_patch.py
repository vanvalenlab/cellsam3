"""
Triton Patch for B200 (Blackwell) Compatibility

SAM3's loss functions use Triton kernels that aren't yet compatible with
B200's sm_100 architecture. This patch monkey-patches the sigmoid_focal_loss
function to use the PyTorch fallback implementation instead.

Usage:
    import triton_patch  # Must be imported before SAM3 loss modules
    triton_patch.apply()
"""

import logging

logger = logging.getLogger(__name__)

_patched = False


def apply():
    """Apply the Triton patch to SAM3 loss functions."""
    global _patched
    if _patched:
        return

    try:
        import sam3.train.loss.loss_fns as loss_fns

        # Store reference to original function
        original_sigmoid_focal_loss = loss_fns.sigmoid_focal_loss

        # Create wrapper that forces triton=False
        def patched_sigmoid_focal_loss(
            inputs,
            targets,
            num_boxes,
            alpha: float = 0.25,
            gamma: float = 2,
            loss_on_multimask=False,
            reduce=True,
            triton=True,  # Original default, but we'll override
        ):
            # Force PyTorch implementation instead of Triton
            return original_sigmoid_focal_loss(
                inputs=inputs,
                targets=targets,
                num_boxes=num_boxes,
                alpha=alpha,
                gamma=gamma,
                loss_on_multimask=loss_on_multimask,
                reduce=reduce,
                triton=False,  # Force PyTorch fallback
            )

        # Apply the patch
        loss_fns.sigmoid_focal_loss = patched_sigmoid_focal_loss

        _patched = True
        logger.info("Triton patch applied: sigmoid_focal_loss now uses PyTorch backend")

    except ImportError as e:
        logger.warning(f"Could not apply Triton patch: {e}")
    except Exception as e:
        logger.error(f"Error applying Triton patch: {e}")


# Auto-apply on import
apply()
