"""Regression tests for review fixes in weights, CLI, objects and lineage (standalone)."""

from __future__ import annotations

import hashlib
import io
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from lineage_bundle import make_random_bundle  # noqa: E402

from cellsam3 import _weights, cli, model as loader  # noqa: E402
from cellsam3.video import TrackedVideo, TrackingConfig, Weights, detections as dt, objects as ob  # noqa: E402
from cellsam3.video import api, model as vmodel, run as vrun  # noqa: E402
from cellsam3.video.frames import frame_digits, frame_number, gray_raw  # noqa: E402
from cellsam3.video.lineage.candidates import build_cands, cands_view, load_config  # noqa: E402
from cellsam3.video.lineage.decode import decode  # noqa: E402
from cellsam3.video.lineage.predict import BUNDLE_KIND, _torch_settings, predict_bundle  # noqa: E402
from cellsam3.video.lineage.stats import Lineage, stats_from_labels  # noqa: E402
from cellsam3.video.pipeline import objects_and_lineage  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Weight caching, URL handling, and SHA-256 cleanup
# ---------------------------------------------------------------------------
def test_weights_custom_hf_repo_does_not_shadow_default_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    default_file = tmp_path / "cellsam3.pt"
    default_file.write_bytes(b"default-repo-bytes")
    _weights._source_sidecar(default_file).write_text("vanvalenlab/cellsam3\n")

    calls = []

    def fake_fetch_hf(repo_id, filename, dest_dir, revision=None):
        calls.append((repo_id, filename))
        p = Path(dest_dir) / filename
        p.write_bytes(b"custom-repo-bytes")
        return p

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch_hf)
    monkeypatch.setenv("CELLSAM3_HF_REPO", "custom/fork")

    resolved = _weights.resolve_weights("image")
    assert resolved == default_file
    assert resolved.read_bytes() == b"custom-repo-bytes"
    assert calls == [("custom/fork", "cellsam3.pt")]


def test_weights_hf_uris_from_different_repos_do_not_collide(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))

    def fake_fetch_hf(repo_id, filename, dest_dir, revision=None):
        out = Path(dest_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(repo_id.encode())
        return out

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch_hf)

    p1 = _weights.resolve_weights("hf://alice/repo1/model.pt")
    p2 = _weights.resolve_weights("hf://bob/repo2/model.pt")
    assert p1 != p2
    assert p1.read_bytes() == b"alice/repo1"
    assert p2.read_bytes() == b"bob/repo2"


def test_weights_presigned_urls_strip_query_and_separate_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    fetches = []

    def fake_urlopen(url, timeout=60):
        fetches.append(url)
        body = b"a" if "/a/" in url else b"b"
        return io.BytesIO(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    u1 = "https://storage.example.com/b/cellsam3.pt?X-Amz-Signature=" + ("a" * 260)
    u1_rotated = "https://storage.example.com/b/cellsam3.pt?X-Amz-Signature=" + ("b" * 260)
    u2 = "https://storage.example.com/a/cellsam3.pt"

    p1 = _weights.resolve_weights(u1)
    assert p1.name == "cellsam3.pt"
    assert p1.read_bytes() == b"b"
    # Rotated presigned token for the same object hits cache without re-downloading
    assert _weights.resolve_weights(u1_rotated) == p1
    assert len(fetches) == 1

    # Different URL path with same basename does not collide
    p2 = _weights.resolve_weights(u2)
    assert p2 != p1 and p2.read_bytes() == b"a"


def test_weights_sha256_mismatch_unlinks_bad_download(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    monkeypatch.setattr(
        _weights,
        "_manifest_checkpoints",
        lambda: {
            "image": {
                "file": "cellsam3.pt",
                "hf_repo": "vanvalenlab/cellsam3",
                "sha256": hashlib.sha256(b"expected").hexdigest(),
            }
        },
    )

    def fake_fetch_hf(repo_id, filename, dest_dir, revision=None):
        p = Path(dest_dir) / filename
        p.write_bytes(b"tampered")
        return p

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch_hf)
    with pytest.raises(RuntimeError, match="sha256"):
        _weights.resolve_weights("image")
    assert not (tmp_path / "cellsam3.pt").exists()


# ---------------------------------------------------------------------------
# Runtime patches, RNG preservation, flat assembled dicts, multi-page PIL
# ---------------------------------------------------------------------------
def test_image_and_video_fused_mlp_patches_compose(monkeypatch):
    def fake_kernel(activation, linear, mat1):
        if torch.is_grad_enabled():
            raise RuntimeError("fused kernel forbids autograd")
        return torch.nn.functional.gelu(linear(mat1)).to(torch.bfloat16)

    fake_sam3 = types.ModuleType("sam3")
    fake_perflib = types.ModuleType("sam3.perflib")
    fake_fused = types.ModuleType("sam3.perflib.fused")
    fake_model = types.ModuleType("sam3.model")
    fake_vitdet = types.ModuleType("sam3.model.vitdet")
    fake_fused.addmm_act = fake_kernel
    fake_vitdet.addmm_act = fake_kernel
    fake_perflib.fused = fake_fused
    fake_model.vitdet = fake_vitdet

    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.perflib", fake_perflib)
    monkeypatch.setitem(sys.modules, "sam3.perflib.fused", fake_fused)
    monkeypatch.setitem(sys.modules, "sam3.model", fake_model)
    monkeypatch.setitem(sys.modules, "sam3.model.vitdet", fake_vitdet)

    # Apply video patch first, then image patch (the order that previously clobbered grad fallback)
    vmodel.apply_runtime_patches()
    loader._apply_fused_mlp_dtype()

    lin = nn.Linear(4, 4)
    x = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
    out_grad = fake_vitdet.addmm_act(torch.nn.GELU, lin, x)
    assert out_grad.dtype == torch.float32 and out_grad.requires_grad
    with torch.no_grad():
        out_nograd = fake_vitdet.addmm_act(torch.nn.GELU, lin, x.detach())
    assert out_nograd.dtype == torch.float32


def test_grow_queries_preserves_rng_and_flat_assembled_dict_loads(tmp_path, monkeypatch):
    from test_weights import _Demo, _fake_predictor

    _fake_predictor(monkeypatch, n_stock=3)
    trained = _Demo(6)
    flat = {f"module.{k}": v.clone() for k, v in trained.state_dict().items()}
    flat["lineage_bundle"] = {"kind": BUNDLE_KIND, "params_key": "a33373fa51cb"}
    ckpt = tmp_path / "flat_assembled.pt"
    torch.save(flat, ckpt)

    torch.manual_seed(12345)
    expected_next = torch.randn(4)
    torch.manual_seed(12345)

    demo = vmodel.build_model(Weights(detector=str(ckpt)))
    actual_next = torch.randn(4)
    assert torch.equal(actual_next, expected_next)
    assert demo.detector.transformer.decoder.num_queries == 6
    assert demo.lineage_ckpt == flat["lineage_bundle"]


def test_cli_read_image_pil_fallback_preserves_multipage_tiff(tmp_path, monkeypatch):
    import skimage.io
    from PIL import Image

    pages = [
        Image.fromarray(np.full((8, 8), 10, dtype=np.uint8)),
        Image.fromarray(np.full((8, 8), 200, dtype=np.uint8)),
    ]
    tif = tmp_path / "two_channel.tif"
    pages[0].save(tif, save_all=True, append_images=pages[1:])

    def raise_imagecodecs(path):
        raise ValueError("requires the 'imagecodecs' package")

    monkeypatch.setattr(skimage.io, "imread", raise_imagecodecs)
    arr = cli._read_image(str(tif))
    assert arr.shape == (2, 8, 8)
    assert int(arr[0, 0, 0]) == 10 and int(arr[1, 0, 0]) == 200


# ---------------------------------------------------------------------------
# Upfront validation, MemoryError propagation, frame helpers, object checks
# ---------------------------------------------------------------------------
def test_upfront_lineage_validation_fails_before_tracking(tmp_path):
    from test_detections import CFG, DetDemo

    demo = DetDemo()
    frames = np.zeros((4, 32, 32), dtype=np.uint8)
    cfg = TrackingConfig(**CFG)

    with pytest.raises(FileNotFoundError):
        api.track_video(demo, frames, config=cfg, lineage=str(tmp_path / "missing.pt"), verbose=False)
    assert not demo.calls  # failed before running the GPU tracker

    with pytest.raises(ValueError, match="kind"):
        api.track_video(demo, frames, config=cfg, lineage_config={"kind": "wrong"}, verbose=False)
    assert not demo.calls

    # objects_and_lineage also validates bundle even when trk is all zeros
    empty = np.zeros((4, 16, 16), np.uint16)
    with pytest.raises(FileNotFoundError):
        objects_and_lineage(
            empty,
            np.zeros((0, 4), np.int64),
            empty,
            empty.astype(np.float32),
            bundle=str(tmp_path / "missing.pt"),
            verbose=False,
        )


def test_memory_error_in_objects_is_not_swallowed(monkeypatch):
    import test_tracking_fakes as fk
    from test_detections import CFG, DetDemo

    frames = np.stack(fk.blob_frames(6))
    monkeypatch.setattr(ob, "plain_df", lambda *a, **k: (_ for _ in ()).throw(MemoryError("host OOM")))
    with pytest.raises(MemoryError, match="host OOM"):
        api.track_video(DetDemo(), frames, config=TrackingConfig(**CFG), verbose=False)


def test_frame_helpers_and_narrow_dtype_admission():
    with pytest.raises(ValueError, match="no frame number"):
        frame_number("thumbnail.tif")
    assert frame_digits("t000.tif") == 3
    assert frame_digits("t0000.tif") == 4
    assert frame_digits("frame_005.tif") == 3
    assert gray_raw(np.ones((2, 16, 20), dtype=np.uint8)).shape == (16, 20)
    assert dt.relabel_consecutive(np.zeros((0, 0), dtype=np.int32)).shape == (0, 0)

    # uint8 trk with label 255 admitting a daughter at T-1 must widen to uint16, not wrap to 0
    trk = np.zeros((4, 32, 32), dtype=np.uint8)
    trk[:, 4:14, 4:14] = 255
    det = trk.astype(np.uint16)
    det[3, 4:14, 16:26] = 2  # nearby free DET cell on T-1
    raw = ((trk > 0) | (det > 0)).astype(np.float32) * 1000.0 + 100.0
    rows = np.array([[255, 0, 3, 0]], dtype=np.int64)
    term, term_rows, changed = ob.admit_terminal(trk, rows, det, raw)
    assert 3 in changed
    assert term.dtype == np.uint16
    assert 256 in set(np.unique(term[3]).tolist())
    assert not [p for p in ob.validate_ctc(term, term_rows) if p.startswith("FATAL")]

    # validate_ctc detects non-zero masks when rows is empty
    probs = ob.validate_ctc(trk, np.zeros((0, 4), np.int64))
    assert any("FATAL mask_not_in_track" in p for p in probs)


# ---------------------------------------------------------------------------
# Lineage: empty stacks, float [0, 1] frames, autocast, NaN safety, standalone pipeline
# ---------------------------------------------------------------------------
def test_lineage_empty_stack_and_overflow_guard():
    lin = Lineage({})
    assert lin.comp_tracks().shape == (0, 4)
    lc = load_config()
    empty_trk = np.zeros((5, 32, 32), dtype=np.uint16)
    empty_raw = np.zeros((5, 32, 32), dtype=np.float32)
    cands = build_cands(empty_trk, np.zeros((0, 4), np.int64), empty_raw, lc["cand"])
    bundle = make_random_bundle(None, lc["cand"], seed=0)
    logits = predict_bundle(bundle, cands_view(cands))
    dec = decode(cands, logits, cands["stats"], lc["decode"], 0.0)
    assert dec["lin"].comp_tracks().shape == (0, 4)

    # Segment ID >= 65536 is refused on cut
    high = Lineage({65535: {"b": 0, "e": 3}})
    with pytest.raises(ValueError, match="65535"):
        high.cut(65535, 2)


def test_torch_settings_restores_flags_and_autocast_works():
    before = torch.are_deterministic_algorithms_enabled()
    with pytest.raises(ValueError, match="threads"):
        with _torch_settings(0):
            pass
    assert torch.are_deterministic_algorithms_enabled() == before

    # Build a sequence with real candidates + NaN/Inf raw pixels and run under CPU bfloat16 autocast
    T, H, W = 8, 64, 64
    yy, xx = np.ogrid[:H, :W]
    lab = np.zeros((T, H, W), dtype=np.uint16)
    for t in range(4):
        lab[t][(yy - 32) ** 2 + (xx - 32) ** 2 <= 49] = 1
    for t in range(4, T):
        lab[t][(yy - 24) ** 2 + (xx - 32) ** 2 <= 25] = 2
        lab[t][(yy - 40) ** 2 + (xx - 32) ** 2 <= 25] = 3
    raw = (lab > 0).astype(np.float32) * 800.0 + 150.0
    raw[3, 0, 0] = np.nan
    raw[4, 0, 1] = np.inf

    lc = load_config()
    stats, _ = stats_from_labels(lab)
    rows = Lineage(stats).comp_tracks()
    cands = build_cands(lab, rows, raw, lc["cand"])
    assert len(cands["group_meta"]) >= 1
    assert np.isfinite(cands["mother_x"]).all()
    assert np.isfinite(cands["mother_dag_x"]).all()

    bundle = make_random_bundle(None, lc["cand"], seed=2, cands=cands_view(cands))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits = predict_bundle(bundle, cands_view(cands))
    assert all(np.isfinite(v).all() for v in logits.values())
    dec = decode(cands, logits, cands["stats"], lc["decode"], -5.0)
    assert dec["check_dag"] == []


def test_track_video_float01_frames_do_not_collapse_lineage_crops(tmp_path, monkeypatch):
    import test_tracking_fakes as fk
    from test_detections import CFG, DetDemo

    u8_frames = np.stack(fk.blob_frames(10, divide_at=5))  # uint8 0..255
    f01_frames = u8_frames.astype(np.float32) / 255.0      # float32 in [0, 1]
    lc = load_config()
    bundle_path = tmp_path / "b.pt"
    make_random_bundle(bundle_path, lc["cand"], seed=5)

    seen_crops = []
    orig_build_cands = build_cands

    def spy_build_cands(*args, **kwargs):
        out = orig_build_cands(*args, **kwargs)
        seen_crops.append(out["group_img"].copy())
        return out

    monkeypatch.setattr("cellsam3.video.lineage.candidates.build_cands", spy_build_cands)
    cfg = TrackingConfig(**CFG)
    r_u8 = api.track_video(DetDemo(), u8_frames, config=cfg, lineage=str(bundle_path), verbose=False)
    r_f01 = api.track_video(DetDemo(), f01_frames, config=cfg, lineage=str(bundle_path), verbose=False)

    assert len(seen_crops) == 2 and len(seen_crops[0]) > 0
    # Float [0, 1] input produces the exact same visual crop dynamic range as uint8 [0, 255]
    np.testing.assert_allclose(seen_crops[0][:, :4], seen_crops[1][:, :4], atol=1)
    np.testing.assert_array_equal(r_u8.labels, r_f01.labels)
    np.testing.assert_array_equal(r_u8.rows, r_f01.rows)


def test_packaging_includes_sam_license_and_json_assets():
    from setuptools.dist import Distribution
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lic_patterns = cfg["tool"]["setuptools"]["license-files"]
    assert "licenses/*" in lic_patterns
    pkg_data = cfg["tool"]["setuptools"]["package-data"]
    assert "deploy_manifest.json" in pkg_data["cellsam3"]
    assert "lineage.json" in pkg_data["cellsam3.video.lineage"]
    dist = Distribution({"script_name": "setup.py", "packages": ["cellsam3", "cellsam3.video", "cellsam3.video.lineage"], "package_data": pkg_data})
    cmd = dist.get_command_obj("build_py")
    cmd.ensure_finalized()
    outputs = {Path(p).name for p in cmd.get_outputs()}
    assert {"deploy_manifest.json", "lineage.json"} <= outputs
