"""Weight loading.

CPU tests use tiny fake models and state dicts: the tracker -> image key mapping of
`cellsam3.load_model`, the optional backbone of `video.model.build_model`, the `detector=`
alias of `load_video_model`, and the manifest.
"""

from __future__ import annotations

import json
import pickle
import sys
import types

import pytest
import torch
import torch.nn as nn

from cellsam3 import cli
from cellsam3 import model as loader
from cellsam3.video import api
from cellsam3.video import model as vmodel
from cellsam3.video.config import Weights
from cellsam3.video.lineage.predict import BUNDLE_KIND, load_bundle


# ---------------------------------------------------------------------------
# tracker -> image key mapping
# ---------------------------------------------------------------------------
def test_tracker_keys_map_to_image_keys():
    t = torch.zeros(1)
    sd = {
        "detector.backbone.vision_backbone.trunk.w": t,
        "detector.transformer.decoder.query_embed.weight": t,
        "detector.geometry_encoder.norm.weight": t,
        "detector.segmentation_head.mask_predictor.b": t,
        "detector.dot_prod_scoring.hs_proj.weight": t,
        "detector.something_else.x": t,  # not routed by _ROUTES -> dropped
        "tracker.model.memory_encoder.w": t,  # the tracker -> dropped
    }
    out = loader.tracker_to_image_state_dict(sd)
    assert list(out) == [
        "backbone.vision_backbone.trunk.w",
        "transformer.decoder.query_embed.weight",
        "geometry_encoder.norm.weight",
        "segmentation_head.mask_predictor.b",
        "dot_prod_scoring.hs_proj.weight",
    ]
    # the mapping is the exact inverse of the video routing for every routed key
    for k in out:
        assert vmodel._route(k)[1] == "detector." + k


def test_image_format_is_unchanged():
    sd = {"backbone.a": torch.zeros(1), "promptable_decoder.b": torch.zeros(1)}
    assert loader.tracker_to_image_state_dict(sd) is sd


class _Decoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.query_embed = nn.Embedding(n, 3)
        self.reference_points = nn.Embedding(n, 4)
        self.num_queries = n


class _Transformer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.decoder = _Decoder(n)


class _ImageModel(nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.backbone = nn.Linear(2, 2)
        self.transformer = _Transformer(n)


def test_load_model_reads_tracker_format(tmp_path, monkeypatch):
    """End to end through `load_model` with a fake SAM 3 builder (CPU)."""
    fake = types.ModuleType("sam3.model_builder")
    fake.build_sam3_image_model = lambda **kw: _ImageModel(2)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake)
    monkeypatch.setattr(loader, "_default_bpe_path", lambda p=None: None)

    ref = _ImageModel(5)
    torch.nn.init.normal_(ref.backbone.weight)
    tracker_sd = {"detector." + k: v.clone() for k, v in ref.state_dict().items()}
    tracker_sd["tracker.model.w"] = torch.ones(7)
    path = tmp_path / "graft.pt"
    torch.save({"model_state_dict": tracker_sd, "phase2": {}}, path)

    m = loader.load_model(path, device="cpu", patches=())
    got = m.state_dict()
    assert m.transformer.decoder.query_embed.weight.shape[0] == 5
    assert set(got) == set(ref.state_dict())
    for k, v in ref.state_dict().items():
        assert torch.equal(got[k], v), k


def test_load_model_requires_every_image_tensor(tmp_path, monkeypatch):
    fake = types.ModuleType("sam3.model_builder")
    fake.build_sam3_image_model = lambda **kw: _ImageModel(2)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake)
    monkeypatch.setattr(loader, "_default_bpe_path", lambda p=None: None)
    path = tmp_path / "partial.pt"
    torch.save({"backbone.weight": torch.zeros(2, 2)}, path)
    with pytest.raises(RuntimeError, match=r"missing .*backbone.bias"):
        loader.load_model(path, device="cpu", patches=())


@pytest.mark.parametrize(
    "read",
    [
        lambda p: loader.load_model(p, device="cpu", patches=()),
        vmodel.read_state_dict,
        lambda p: vmodel.load_detector_weights(None, p),
        vmodel.detector_query_count,
        lambda p: vmodel.build_model(Weights(detector=p)),
        load_bundle,
    ],
)
def test_checkpoint_readers_reject_serialized_modules(tmp_path, read):
    path = tmp_path / "module.pt"
    torch.save(nn.Linear(2, 2), path)
    with pytest.raises(pickle.UnpicklingError):
        read(str(path))


# ---------------------------------------------------------------------------
# build_model: optional backbone
# ---------------------------------------------------------------------------
class _Detector(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.backbone = nn.Linear(2, 2)
        self.transformer = _Transformer(n)


class _Demo(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.detector = _Detector(n)
        self.tracker = nn.Module()
        self.tracker.model = nn.Linear(2, 1)


def _fake_predictor(monkeypatch, n_stock):
    demo = _Demo(n_stock)
    monkeypatch.setattr(vmodel, "apply_runtime_patches", lambda: [])
    monkeypatch.setattr(
        vmodel, "build_predictor", lambda *a, **k: types.SimpleNamespace(model=demo)
    )
    return demo


def test_build_model_without_backbone_grows_queries(tmp_path, monkeypatch):
    _fake_predictor(monkeypatch, n_stock=3)
    trained = _Demo(9)
    for p in trained.parameters():
        torch.nn.init.normal_(p)
    path = tmp_path / "graft.pt"
    torch.save({"model_state_dict": trained.state_dict()}, path)
    assert vmodel.detector_query_count(str(path)) == 9

    demo = vmodel.build_model(Weights(detector=str(path), tracker="t.pt"))
    assert demo.detector.transformer.decoder.num_queries == 9
    for k, v in trained.state_dict().items():
        assert torch.equal(demo.state_dict()[k], v), k


def test_build_model_without_tracker_loads_assembled_graft(tmp_path, monkeypatch):
    _fake_predictor(monkeypatch, n_stock=3)
    trained = _Demo(7)
    for p in trained.parameters():
        torch.nn.init.normal_(p)
    path = tmp_path / "graft.pt"
    bundle = {"kind": BUNDLE_KIND, "params_key": "a33373fa51cb"}
    torch.save({"model_state_dict": trained.state_dict(), "lineage_bundle": bundle}, path)

    demo = vmodel.build_model(Weights(detector=str(path)))
    assert demo.detector.transformer.decoder.num_queries == 7
    assert demo.lineage_ckpt == bundle
    for k, v in trained.state_dict().items():
        assert torch.equal(demo.state_dict()[k], v), k


def test_build_model_requires_detector_and_tracker_for_bare_image(tmp_path, monkeypatch):
    _fake_predictor(monkeypatch, n_stock=3)
    with pytest.raises(ValueError, match="weights.detector"):
        vmodel.build_model(Weights(tracker="t.pt"))
    img_only = tmp_path / "img.pt"
    torch.save({"model_state_dict": _ImageModel(4).state_dict()}, img_only)
    with pytest.raises(ValueError, match="weights.tracker"):
        vmodel.build_model(Weights(detector=str(img_only)))


def test_detector_query_count_rejects_image_format(tmp_path):
    path = tmp_path / "img.pt"
    torch.save({"model_state_dict": _ImageModel(4).state_dict()}, path)
    with pytest.raises(ValueError, match="tracker-format"):
        vmodel.detector_query_count(str(path))


# ---------------------------------------------------------------------------
# load_video_model: weights= and its old name detector=
# ---------------------------------------------------------------------------
@pytest.fixture
def captured(monkeypatch):
    seen = {}

    def fake_build(weights, **kw):
        seen["weights"] = weights
        return types.SimpleNamespace()

    monkeypatch.setattr(vmodel, "build_model", fake_build)
    return seen


def test_load_video_model_weights(captured):
    demo = api.load_video_model("g.pt", "tr.pt", "ln.pt")
    assert captured["weights"] == Weights("g.pt", None, "tr.pt", None)
    assert demo.lineage_ckpt == "ln.pt"

    demo2 = api.load_video_model("g.pt")
    assert captured["weights"] == Weights("g.pt", None, None, None)
    assert demo2.lineage_ckpt is None

    demo3 = api.load_video_model()
    assert captured["weights"] == Weights("video", None, None, None)


def test_load_video_model_old_names(captured):
    demo = api.load_video_model(detector="d.pt", backbone="b.pt", tracker="tr.pt")
    assert captured["weights"] == Weights("d.pt", "b.pt", "tr.pt", None)
    assert demo.lineage_ckpt is None


def test_load_video_model_argument_errors(captured):
    with pytest.raises(ValueError, match="not both"):
        api.load_video_model("a.pt", "tr.pt", detector="b.pt")
    with pytest.raises(ValueError, match="weights"):
        api.load_video_model(tracker="tr.pt")
    with pytest.raises(ValueError, match="weights"):
        api.load_video_model("")
    assert "weights" not in captured


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def test_manifest(capsys):
    assert cli.main(["manifest"]) == 0
    m = json.loads(capsys.readouterr().out)
    ck = m["checkpoints"]
    assert set(ck) == {"image", "weights", "lineage", "sam3_multiplex"}
    assert ck["image"]["file"] == "cellsam3.pt"
    assert len(ck["image"]["sha256"]) == 64 and ck["image"]["sha256"].startswith("19d3c280")
    assert ck["weights"]["file"] == "cellsam3_video.pt"
    assert len(ck["weights"]["sha256"]) == 64 and ck["weights"]["sha256"].startswith("e7806c3a")
    assert ck["lineage"]["file"] == "cellsam3_lineage.pt"
    assert ck["lineage"]["sha256"].startswith("ca841e15")
    assert ck["lineage"]["params_key"] == "a33373fa51cb"
    assert ck["sam3_multiplex"]["file"] == "sam3.1_multiplex.pt"
    assert len(ck["sam3_multiplex"]["sha256"]) == 64
