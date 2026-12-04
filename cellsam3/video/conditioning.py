"""Preserve an encoded frame for surviving cells when SAM removes a shared anchor."""

from contextlib import ExitStack, contextmanager


def _candidate(state, survivors):
    """Return the newest non-input frame with a complete single-bucket survivor layout."""
    import torch

    packed = state["multiplex_state"]
    if getattr(packed, "num_buckets", None) != 1:
        return None
    inputs = set().union(*state["consolidated_frame_inds"].values())
    for key in ("point_inputs_per_obj", "mask_inputs_per_obj"):
        for frames in state[key].values():
            inputs.update(frames)
    rows = {oid: state["obj_id_to_idx"].get(oid) for oid in survivors}
    if any(not isinstance(i, int) or i < 0 for i in rows.values()):
        return None
    outputs = state["output_dict"]["non_cond_frame_outputs"]
    for f in sorted(outputs.keys() - inputs, reverse=True):
        out = outputs[f]
        if not out or any(
            out.get("local_obj_id_to_idx", {}).get(o) != i for o, i in rows.items()
        ):
            continue
        mem, ptr, masks, scores = (
            out.get(k)
            for k in (
                "maskmem_features",
                "obj_ptr",
                "pred_masks",
                "object_score_logits",
            )
        )
        pos = out.get("maskmem_pos_enc")
        if not all(torch.is_tensor(x) for x in (mem, ptr, masks, scores)):
            continue
        if (
            mem.ndim != 4
            or mem.shape[0] != 1
            or ptr.ndim != 3
            or ptr.shape[:2] != (1, packed.multiplex_count)
            or masks.ndim != 4
            or masks.shape[1] != 1
            or scores.ndim < 1
            or scores.shape[0] != masks.shape[0]
            or max(rows.values()) >= len(masks)
            or not isinstance(pos, (list, tuple))
            or not pos
            or any(not torch.is_tensor(x) or x.shape != mem.shape for x in pos)
        ):
            continue
        if not all(torch.isfinite(x).all().item() for x in (mem, ptr, *pos)):
            continue
        for i in rows.values():
            per_obj = (
                state["output_dict_per_obj"]
                .get(i, {})
                .get("non_cond_frame_outputs", {})
                .get(f)
            )
            if (
                not per_obj
                or not torch.is_tensor(per_obj.get("pred_masks"))
                or not torch.equal(per_obj["pred_masks"], masks[i : i + 1])
                or not torch.isfinite(scores[i]).all().item()
                or not torch.isfinite(masks[i]).all().item()
                or not (masks[i] > 0).any().item()
            ):
                break
        else:
            return f
    return None


@contextmanager
def preserve_conditioning(demo, events, window):
    """Wrap the underlying tracker only for this text window and restore it on exit."""
    if events is None:
        yield
        return
    tracker = getattr(getattr(demo, "tracker", None), "model", None)
    # A caller can supply its own predictor; require the receiver used by the deployed model.
    if tracker is None or not all(
        callable(getattr(tracker, name, None))
        for name in ("remove_objects", "clear_all_points_in_frame")
    ):
        raise ValueError(
            "preserve_conditioning needs the SAM 3.1 multiplex video tracker"
        )
    clear, remove = tracker.clear_all_points_in_frame, tracker.remove_objects
    active_state, survivors = None, set()

    def remove_objects(inference_state, obj_ids, *args, **kwargs):
        nonlocal active_state, survivors
        previous = active_state, survivors
        removed = list(obj_ids)
        active_state, survivors = (
            inference_state,
            set(inference_state["obj_ids"]) - set(removed),
        )
        try:
            return remove(inference_state, removed, *args, **kwargs)
        finally:
            active_state, survivors = previous

    def clear_all_points_in_frame(inference_state, frame_idx, obj_id, *args, **kwargs):
        s = inference_state
        if (
            s is active_state
            and survivors
            and set(s["output_dict"]["cond_frame_outputs"]) == {frame_idx}
        ):
            owner = s["obj_id_to_idx"][obj_id]
            other_input = any(
                frame_idx in frames
                for key in ("point_inputs_per_obj", "mask_inputs_per_obj")
                for idx, frames in s[key].items()
                if idx != owner
            )
            if not other_input:
                candidate = _candidate(s, survivors)
                events.append(
                    {
                        "window": window,
                        "owner": int(obj_id),
                        "survivors": sorted(survivors),
                        "previous_anchor_local": int(frame_idx),
                        "new_anchor_local": candidate,
                    }
                )
                if candidate is not None:
                    for outputs in (
                        s["output_dict"],
                        *s["output_dict_per_obj"].values(),
                    ):
                        output = outputs["non_cond_frame_outputs"].pop(candidate, None)
                        if output is not None:
                            outputs["cond_frame_outputs"][candidate] = output
        return clear(s, frame_idx, obj_id, *args, **kwargs)

    # Stock remove_objects calls self.clear_all_points_in_frame on tracker.model.
    # Installing the clear hook on the forwarding facade would silently bypass it.
    with ExitStack() as stack:
        for name, hook in (
            ("remove_objects", remove_objects),
            ("clear_all_points_in_frame", clear_all_points_in_frame),
        ):
            if name in vars(tracker):
                stack.callback(setattr, tracker, name, vars(tracker)[name])
            else:
                stack.callback(delattr, tracker, name)
            setattr(tracker, name, hook)
        yield
