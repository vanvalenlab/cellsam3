"""Tests for weight resolution (`cellsam3._weights`), SAM 3.1 Tri-neck detection,
`cellsam3 segment --diameter auto`, and licensing artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

import cellsam3
from cellsam3 import _weights, cli, model as loader

ROOT = Path(__file__).resolve().parent.parent


def test_resolve_weights_local_path_wins(tmp_path, monkeypatch):
    local = tmp_path / "cellsam3.pt"
    local.write_bytes(b"local-checkpoint")
    monkeypatch.chdir(tmp_path)
    # Even though 'cellsam3.pt' is a manifest alias, an existing local file wins without network.
    assert _weights.resolve_weights("cellsam3.pt") == Path("cellsam3.pt")
    assert _weights.resolve_weights(local) == local


def test_resolve_weights_hf_uri_and_alias_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    calls = []

    def fake_fetch_hf(repo_id, filename, dest_dir, revision=None):
        assert revision is None
        calls.append((repo_id, filename))
        out = Path(dest_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"payload-" + filename.encode())
        return out

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch_hf)
    # Custom HF repo skips manifest sha256 pin so synthetic payload succeeds
    monkeypatch.setenv("CELLSAM3_HF_REPO", "org/custom-repo")

    p1 = _weights.resolve_weights("video")
    assert p1 == tmp_path / "cellsam3_video.pt"
    assert calls == [("org/custom-repo", "cellsam3_video.pt")]

    # Second call hits cache with zero network fetches
    p2 = _weights.resolve_weights("video")
    assert p2 == p1 and len(calls) == 1

    # Explicit hf:// URI
    p3 = _weights.resolve_weights("hf://vanvalenlab/cellsam3/sub/extra.pt")
    assert p3 == tmp_path / "sub/extra.pt"
    assert calls[-1] == ("vanvalenlab/cellsam3", "sub/extra.pt")


def test_resolve_weights_sha256_mismatch_redownloads(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    good_bytes = b"verified-weights"
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    monkeypatch.setattr(
        _weights,
        "_manifest_checkpoints",
        lambda: {
            "image": {
                "file": "cellsam3.pt",
                "hf_repo": "vanvalenlab/cellsam3",
                "sha256": good_sha,
                "hf_revision": "a" * 40,
            }
        },
    )
    bad_cached = tmp_path / "cellsam3.pt"
    bad_cached.write_bytes(b"corrupted-partial")

    def fake_fetch_hf(repo_id, filename, dest_dir, revision=None):
        assert revision == "a" * 40
        p = Path(dest_dir) / filename
        p.write_bytes(good_bytes)
        return p

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch_hf)
    resolved = _weights.resolve_weights("image")
    assert resolved.read_bytes() == good_bytes


def test_resolve_weights_env_override_and_unknown_missing(tmp_path, monkeypatch):
    local = tmp_path / "override.pt"
    local.write_bytes(b"x")
    monkeypatch.setenv("CELLSAM3_VIDEO_WEIGHTS", str(local))
    assert cellsam3.resolve_weights("video") == local
    assert cellsam3.resolve_weights(None, kind="video") == local

    with pytest.raises(FileNotFoundError):
        cellsam3.resolve_weights(str(tmp_path / "does_not_exist.pt"))
    with pytest.raises(ValueError, match="hf://"):
        cellsam3.resolve_weights("hf://bad-uri")


def test_sam31_tri_neck_detection_and_dispatch(tmp_path, monkeypatch):
    assert loader._is_sam31_state_dict({"backbone.vision_backbone.interactive_convs.0.w": torch.zeros(1)})
    assert loader._is_sam31_state_dict({"backbone.vision_backbone.propagation_convs.0.w": torch.zeros(1)})
    assert not loader._is_sam31_state_dict({"backbone.vision_backbone.sam2_convs.0.w": torch.zeros(1)})

    class _TriModel(nn.Module):
        def __init__(self, n=2):
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.vision_backbone = nn.Module()
            self.backbone.vision_backbone.interactive_convs = nn.Linear(2, 2)
            self.transformer = nn.Module()
            self.transformer.decoder = nn.Module()
            self.transformer.decoder.query_embed = nn.Embedding(n, 3)
            self.transformer.decoder.reference_points = nn.Embedding(n, 4)
            self.transformer.decoder.num_queries = n

    called = {}

    def fake_tri(bpe_path=None, interactive=False):
        called["tri"] = (bpe_path, interactive)
        return _TriModel(2)

    monkeypatch.setattr(loader, "_build_tri_image_model", fake_tri)
    monkeypatch.setattr(loader, "_default_bpe_path", lambda p=None: "/fake/bpe.gz")

    ref = _TriModel(6)
    ckpt = tmp_path / "tri.pt"
    torch.save({"model_state_dict": ref.state_dict()}, ckpt)
    m = loader.load_model(ckpt, device="cpu", patches=())
    assert called["tri"] == ("/fake/bpe.gz", False)
    assert m.transformer.decoder.query_embed.weight.shape[0] == 6


def test_cli_segment_diameter_auto_and_number(tmp_path, monkeypatch):
    img_path = tmp_path / "sample.npy"
    np.save(img_path, np.zeros((32, 32), dtype=np.uint8))
    seen = {}

    monkeypatch.setattr(loader, "load_model", lambda ckpt, device="cuda": "fake_model")

    def fake_segment(model, image, cell_diameter=None, text_prompt="wholecell", device="cuda"):
        seen["args"] = (model, image.shape, cell_diameter, text_prompt, device)
        return np.zeros((32, 32), dtype=np.int32)

    monkeypatch.setattr(loader, "segment", fake_segment)

    out_path = tmp_path / "out.npy"
    assert cli.main(["segment", str(img_path), "--diameter", "auto", "-o", str(out_path)]) == 0
    assert seen["args"] == ("fake_model", (32, 32), "auto", "wholecell", "cuda")

    assert cli.main(["segment", str(img_path), "--checkpoint", "video", "--diameter", "24.5", "-o", str(out_path)]) == 0
    assert seen["args"][2] == 24.5

    with pytest.raises(SystemExit):
        cli.main(["segment", str(img_path), "--diameter", "-5"])


def test_cli_read_image_falls_back_to_pil_without_imagecodecs(tmp_path, monkeypatch):
    from PIL import Image
    import skimage.io

    tif = tmp_path / "lzw_like.tif"
    arr = np.arange(64, dtype=np.uint16).reshape(8, 8)
    Image.fromarray(arr).save(tif)

    def raise_imagecodecs(path):
        raise ValueError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")

    monkeypatch.setattr(skimage.io, "imread", raise_imagecodecs)
    got = cli._read_image(str(tif))
    assert np.array_equal(got, arr)


def test_license_and_notice_files_present():
    assert (ROOT / "LICENSE").is_file()
    assert (ROOT / "NOTICE").is_file()
    sam_lic = ROOT / "licenses" / "SAM_LICENSE.txt"
    assert sam_lic.is_file()
    assert "SAM License" in sam_lic.read_text()
    # Dead sklearn-importing tiling stubs were removed
    assert not (ROOT / "cellsam3" / "tiling" / "stitcher.py").exists()
    assert not (ROOT / "cellsam3" / "tiling" / "tiled_predictor.py").exists()
    assert not (ROOT / "cellsam3" / "tiling" / "tile_generator.py").exists()


def test_missing_release_artifact_names_local_override(tmp_path, monkeypatch):
    class Missing(Exception):
        response = types.SimpleNamespace(status_code=404)

    def missing(*args):
        raise Missing()

    monkeypatch.delenv("CELLSAM3_VIDEO_WEIGHTS", raising=False)
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    monkeypatch.setattr(_weights, "_fetch_hf", missing)
    with pytest.raises(FileNotFoundError, match="cellsam3_video.pt.*CELLSAM3_VIDEO_WEIGHTS"):
        _weights.resolve_weights("video")
