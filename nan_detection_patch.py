#!/usr/bin/env python3
"""Patch accelerate_trainer.py to add NaN detection and change logit clamping."""

import re

# Read the file
with open('/home/ubuntu/CellSAM3/accelerate_trainer.py', 'r') as f:
    content = f.read()

# 1. Change logit clamp from 100 to 30
content = content.replace(
    "stage_out['pred_logits'] = logits.clone().clamp(-100, 100)",
    "stage_out['pred_logits'] = logits.clone().clamp(-30, 30)"
)
print("1. Changed logit clamp from ±100 to ±30")

# 2. Add NaN detection function - insert after _sanitize_predictions
nan_detection_code = '''
    def _detect_nan_source(self, outputs, prefix=""):
        """Detect which specific tensor contains NaN values.

        Recursively checks all tensors in the outputs and logs which ones have NaN.
        Returns True if any NaN was found.
        """
        import torch
        found_nan = False

        if hasattr(outputs, '__iter__') and not isinstance(outputs, (str, torch.Tensor)):
            # It's a list or iterable
            if hasattr(outputs, 'items'):
                # Dict-like
                for key, value in outputs.items():
                    if self._detect_nan_source(value, f"{prefix}.{key}" if prefix else key):
                        found_nan = True
            else:
                # List-like
                try:
                    for i, item in enumerate(outputs):
                        if self._detect_nan_source(item, f"{prefix}[{i}]"):
                            found_nan = True
                except TypeError:
                    pass  # Not iterable after all
        elif isinstance(outputs, torch.Tensor):
            nan_count = torch.isnan(outputs).sum().item()
            inf_count = torch.isinf(outputs).sum().item()
            if nan_count > 0 or inf_count > 0:
                found_nan = True
                try:
                    valid_vals = outputs[~torch.isnan(outputs) & ~torch.isinf(outputs)]
                    min_val = valid_vals.min().item() if len(valid_vals) > 0 else 'all_invalid'
                    max_val = valid_vals.max().item() if len(valid_vals) > 0 else 'all_invalid'
                except:
                    min_val = max_val = 'error'
                logger.error(
                    f"[NaN DETECTED] {prefix}: shape={list(outputs.shape)}, "
                    f"dtype={outputs.dtype}, NaN={nan_count}, Inf={inf_count}, "
                    f"min={min_val}, max={max_val}"
                )
        elif hasattr(outputs, '__dict__'):
            # Object with attributes - check common SAM3 output fields
            for attr_name in ['pred_logits', 'pred_boxes', 'pred_masks', 'pred_ious']:
                try:
                    if hasattr(outputs, attr_name):
                        attr_val = getattr(outputs, attr_name)
                        if isinstance(attr_val, torch.Tensor):
                            if self._detect_nan_source(attr_val, f"{prefix}.{attr_name}" if prefix else attr_name):
                                found_nan = True
                except Exception as e:
                    pass

        return found_nan

'''

# Find the end of _sanitize_predictions method
pattern = r'(        return find_stages, had_issues\n\n)(    def _check_gradient_health)'
replacement = r'\1' + nan_detection_code + r'\n\2'
content = re.sub(pattern, replacement, content)
print("2. Added _detect_nan_source() function")

# 3. Add NaN detection call after model forward pass
old_forward = '''                with torch.amp.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.amp_enabled):
                    outputs = self.model(batch)

                # Sanitize predictions'''

new_forward = '''                with torch.amp.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.amp_enabled):
                    outputs = self.model(batch)

                # Detect NaN source before sanitization
                if self._detect_nan_source(outputs, "model_output"):
                    logger.error(f"[NaN DETECTED] Found NaN in model output at step {self.global_step}, batch_idx {batch_idx}")

                # Sanitize predictions'''

content = content.replace(old_forward, new_forward)
print("3. Added NaN detection call after model forward pass")

# Write the modified file
with open('/home/ubuntu/CellSAM3/accelerate_trainer.py', 'w') as f:
    f.write(content)

print("\nPatch applied successfully!")
