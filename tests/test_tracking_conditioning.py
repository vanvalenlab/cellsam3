"""Scoped preservation of a multiplex state's last conditioning anchor."""

from types import SimpleNamespace

import pytest
import torch

from cellsam3.video.conditioning import preserve_conditioning


def state():
    mask = torch.ones((2, 1, 2, 2))
    output = {
        "local_obj_id_to_idx": {10: 0, 11: 1},
        "maskmem_features": torch.ones((1, 4, 2, 2)),
        "maskmem_pos_enc": [torch.ones((1, 4, 2, 2))],
        "obj_ptr": torch.ones((1, 16, 4)),
        "pred_masks": mask,
        "object_score_logits": torch.ones((2, 1)),
    }
    return {
        "multiplex_state": SimpleNamespace(num_buckets=1, multiplex_count=16),
        "obj_ids": [10, 11],
        "obj_id_to_idx": {10: 0, 11: 1},
        "point_inputs_per_obj": {0: {}, 1: {}},
        "mask_inputs_per_obj": {0: {0: True}, 1: {1: True}},
        "consolidated_frame_inds": {
            "cond_frame_outputs": {0},
            "non_cond_frame_outputs": {1},
        },
        "output_dict": {
            "cond_frame_outputs": {0: {}},
            "non_cond_frame_outputs": {1: output, 2: output},
        },
        "output_dict_per_obj": {
            i: {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {2: {"pred_masks": mask[i : i + 1]}},
            }
            for i in (0, 1)
        },
    }


class Tracker:
    def remove_objects(self, s, obj_ids):
        for oid in obj_ids:
            self.clear_all_points_in_frame(s, 0, oid)
        s["obj_ids"] = [oid for oid in s["obj_ids"] if oid not in obj_ids]

    def clear_all_points_in_frame(self, s, frame_idx, obj_id):
        idx = s["obj_id_to_idx"][obj_id]
        s["mask_inputs_per_obj"][idx].pop(frame_idx, None)
        if not any(frame_idx in frames for frames in s["mask_inputs_per_obj"].values()):
            s["output_dict"]["cond_frame_outputs"].pop(frame_idx, None)
            s["consolidated_frame_inds"]["cond_frame_outputs"].discard(frame_idx)
            if not s["output_dict"]["cond_frame_outputs"]:
                s["output_dict"]["non_cond_frame_outputs"].clear()


def demo():
    return SimpleNamespace(tracker=SimpleNamespace(model=Tracker()))


def test_removal_promotes_complete_non_input_frame_only_on_active_model():
    one, other = demo(), demo()
    s, events = state(), []
    with preserve_conditioning(one, events, 16):
        baseline = state()
        other.tracker.model.remove_objects(baseline, [10])
        assert not baseline["output_dict"]["cond_frame_outputs"]
        one.tracker.model.remove_objects(s, [10])
    assert s["obj_ids"] == [11]
    assert set(s["output_dict"]["cond_frame_outputs"]) == {2}
    assert set(s["output_dict"]["non_cond_frame_outputs"]) == {1}
    assert 2 in s["output_dict_per_obj"][1]["cond_frame_outputs"]
    assert s["consolidated_frame_inds"]["non_cond_frame_outputs"] == {1}
    assert events == [
        {
            "window": 16,
            "owner": 10,
            "survivors": [11],
            "previous_anchor_local": 0,
            "new_anchor_local": 2,
        }
    ]
    assert not vars(one.tracker.model)


@pytest.mark.parametrize(
    "cause",
    [
        "no_memory",
        "absent",
        "row_mismatch",
        "per_object_mismatch",
        "missing_row",
        "negative_row",
        "missing_slice",
        "missing_mask",
        "consolidated",
        "input",
        "empty_mask",
        "multiple_buckets",
        "packed_shape",
    ],
)
def test_unsafe_candidate_falls_back_to_stock_reset(cause):
    model, s, events = demo(), state(), []
    out = s["output_dict"]["non_cond_frame_outputs"][2]
    if cause == "no_memory":
        out["maskmem_features"] = None
    elif cause == "absent":
        del out["local_obj_id_to_idx"][11]
    elif cause == "row_mismatch":
        out["local_obj_id_to_idx"][11] = 0
    elif cause == "per_object_mismatch":
        s["output_dict_per_obj"][1]["non_cond_frame_outputs"][2]["pred_masks"] = (
            torch.zeros((1, 1, 2, 2))
        )
    elif cause == "missing_row":
        del s["obj_id_to_idx"][11]
    elif cause == "negative_row":
        s["obj_id_to_idx"][11] = -1
    elif cause == "missing_slice":
        del s["output_dict_per_obj"][1]
    elif cause == "missing_mask":
        del s["output_dict_per_obj"][1]["non_cond_frame_outputs"][2]["pred_masks"]
    elif cause == "consolidated":
        s["consolidated_frame_inds"]["non_cond_frame_outputs"].add(2)
    elif cause == "input":
        s["mask_inputs_per_obj"][1][2] = True
    elif cause == "empty_mask":
        out["pred_masks"][1].zero_()
    elif cause == "multiple_buckets":
        s["multiplex_state"].num_buckets = 2
    else:
        out["obj_ptr"] = torch.ones((1, 8, 4))
    with preserve_conditioning(model, events, 16):
        model.tracker.model.remove_objects(s, [10])
    assert not s["output_dict"]["cond_frame_outputs"]
    assert len(events) == 1 and events[0]["new_anchor_local"] is None


def test_only_owner_leaves_no_survivors_to_promote():
    model, s, events = demo(), state(), []
    with preserve_conditioning(model, events, 16):
        model.tracker.model.remove_objects(s, [10, 11])
    assert not events


def test_restore_original_bound_method_after_removal_exception():
    model, s, events = demo(), state(), []
    t = model.tracker.model

    def broken(s, obj_ids):
        t.clear_all_points_in_frame(s, 0, obj_ids[0])
        raise RuntimeError("failed removal")

    t.remove_objects = broken
    with pytest.raises(RuntimeError, match="failed removal"):
        with preserve_conditioning(model, events, 0):
            t.remove_objects(s, [10])
    assert vars(t) == {"remove_objects": broken}


def test_public_option_dispatches_only_inside_text_window(monkeypatch):
    import test_tracking_fakes as fk
    from cellsam3.video import sequence, track_video

    predictor = fk.ImageDemo()
    predictor.tracker = demo().tracker
    before = vars(predictor.tracker.model).copy()
    stock_window = sequence.track_window

    def check(*args, **kwargs):
        assert "clear_all_points_in_frame" in vars(predictor.tracker.model)
        return stock_window(*args, **kwargs)

    monkeypatch.setattr(sequence, "track_window", check)
    result = track_video(
        predictor,
        fk.blob_frames(3),
        cell_diameter=12,
        text_prompt="nuclear",
        objects=False,
        auto_fit=False,
        max_gpu_gib=100,
        preserve_conditioning=True,
        verbose=False,
    )
    assert result.report["conditioning"] == []
    assert vars(predictor.tracker.model) == before
    with pytest.raises(ValueError, match="requires a text tracking pass"):
        track_video(
            predictor,
            fk.blob_frames(3),
            cell_diameter=12,
            points=[(1, 0, 40, 30)],
            preserve_conditioning=True,
            verbose=False,
        )
