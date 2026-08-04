"""Weight-resolution tests.

All offline: nothing here touches the network. The download backends are exercised only
up to the point where they would make a request.
"""

from pathlib import Path

import pytest

from cellsam3 import _weights


def test_local_path_wins(tmp_path, monkeypatch):
    """An existing file is returned unchanged, even when its name shadows a registry key.

    This is the mid-training-checkpoint guarantee: a path on disk is never second-guessed
    by the registry or by the network.
    """
    ckpt = tmp_path / "flagship"
    ckpt.write_bytes(b"not really a checkpoint")
    monkeypatch.chdir(tmp_path)
    assert _weights.resolve_weights(str(ckpt)) == ckpt
    assert _weights.resolve_weights("flagship") == Path("flagship")  # registry not consulted


def test_env_var_used_when_no_argument(tmp_path, monkeypatch):
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setenv("CELLSAM3_WEIGHTS", str(ckpt))
    assert _weights.resolve_weights() == ckpt


def test_cache_dir_override(monkeypatch):
    monkeypatch.setenv("CELLSAM3_CACHE", "/tmp/cs3-test-cache")
    assert _weights._cache_dir() == Path("/tmp/cs3-test-cache")
    monkeypatch.delenv("CELLSAM3_CACHE")

    # Default is <repo>/weights when that directory is writable -- a checkout keeps its
    # checkpoint beside the code that uses it. An installed wheel usually cannot write
    # into site-packages, and falls back to the shared cellSAM cache.
    default = _weights._cache_dir()
    assert default.name == "weights" or default.parts[-3:] == (
        ".deepcell", "models", "cellsam3"
    )


def test_cache_dir_falls_back_when_repo_is_read_only(monkeypatch, tmp_path):
    """A pip-installed copy cannot write next to its own source; it must still work."""
    monkeypatch.delenv("CELLSAM3_CACHE", raising=False)
    monkeypatch.setattr(_weights.os, "access", lambda *a, **k: False)
    assert _weights._cache_dir().parts[-3:] == (".deepcell", "models", "cellsam3")


@pytest.mark.parametrize("bad", ["hf://onlyone", "hf://owner/repo"])
def test_malformed_hf_source(bad):
    with pytest.raises(ValueError, match="Malformed HuggingFace source"):
        _weights.resolve_weights(bad)


def test_hf_source_splits_repo_and_filename(monkeypatch):
    """owner/repo is the repo id; everything after it is the filename, slashes included."""
    seen = {}

    def fake_fetch(repo, filename, dest_dir):
        seen.update(repo=repo, filename=filename)
        return Path("/dev/null")

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch)
    _weights.resolve_weights("hf://vanvalenlab/cellsam3/subdir/flagship.pt")
    assert seen == {"repo": "vanvalenlab/cellsam3", "filename": "subdir/flagship.pt"}


def test_unknown_source_is_a_clear_error():
    with pytest.raises(FileNotFoundError, match="Could not resolve weights"):
        _weights.resolve_weights("no-such-model")


def test_deepcell_backend_is_stubbed(monkeypatch, tmp_path):
    """Flipping a registry entry to deepcell must fail loudly, not silently no-op.

    Pointed at an empty cache on purpose: every backend checks the cache before its
    network path, so without an isolated CELLSAM3_CACHE this passes or fails depending
    on whether the developer happens to have a checkpoint sitting in the default one.
    """
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    entry = dict(_weights._MODEL_VERSIONS["flagship"], backend="deepcell")
    monkeypatch.setitem(_weights._MODEL_VERSIONS, "flagship", entry)
    with pytest.raises(NotImplementedError, match="not wired up yet"):
        _weights.resolve_weights("flagship")


def test_cached_accepts_unhashed_file(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"abc")
    assert _weights._cached(f, None) is True


def test_cached_rejects_hash_mismatch(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"abc")
    assert _weights._cached(f, "0" * 32) is False
    assert _weights._cached(f, _weights._md5(f)) is True


def test_cached_missing_file():
    assert _weights._cached(Path("/nonexistent/w.pt"), None) is False


def test_md5_matches_hashlib(tmp_path):
    from hashlib import md5

    f = tmp_path / "w.pt"
    payload = b"cellsam3" * 1000
    f.write_bytes(payload)
    assert _weights._md5(f) == md5(payload).hexdigest()


def test_list_models_has_default():
    assert _weights.DEFAULT_MODEL in _weights.list_models()


def test_partial_download_not_left_at_final_path(tmp_path, monkeypatch):
    """An interrupted transfer must not leave a truncated file the cache would later trust."""
    dest = tmp_path / "w.pt"

    class Boom(Exception):
        pass

    class FakeResponse:
        headers = {"Content-Length": "100"}

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"partial"
            raise Boom("connection dropped")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # _fetch_url imports requests inside the function, so patch the module in sys.modules.
    import sys

    fake_requests = type("m", (), {"get": staticmethod(lambda *a, **k: FakeResponse())})
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    with pytest.raises(Boom):
        _weights._fetch_url("https://example.org/w.pt", dest)
    assert not dest.exists()


def test_registry_uses_the_cache_before_the_network(monkeypatch, tmp_path):
    """A cached checkpoint must short-circuit the Hub, as the https:// branch does.

    Without this, every run makes a round-trip. On the default `flagship` entry -- whose
    repo is not published yet -- that surfaces as a 404 traceback on a machine that has
    the checkpoint sitting in its cache, and makes offline use impossible.
    """
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    record = _weights._MODEL_VERSIONS[_weights.DEFAULT_MODEL]
    (tmp_path / record["hf_filename"]).write_bytes(b"not a real checkpoint")

    def explode(*a, **k):
        raise AssertionError("hit the network despite a cache hit")

    monkeypatch.setattr(_weights, "_fetch_hf", explode)
    assert _weights.resolve_weights() == tmp_path / record["hf_filename"]


def test_hf_scheme_uses_the_cache_before_the_network(monkeypatch, tmp_path):
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    (tmp_path / "w.pt").write_bytes(b"not a real checkpoint")

    def explode(*a, **k):
        raise AssertionError("hit the network despite a cache hit")

    monkeypatch.setattr(_weights, "_fetch_hf", explode)
    assert _weights.resolve_weights("hf://owner/repo/w.pt") == tmp_path / "w.pt"


def test_registry_still_downloads_when_the_cache_is_empty(monkeypatch, tmp_path):
    """The short-circuit must not disable fetching for someone who has nothing yet."""
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    called = {}

    def fake_fetch(repo, filename, cache):
        called["repo"] = repo
        return tmp_path / filename

    monkeypatch.setattr(_weights, "_fetch_hf", fake_fetch)
    _weights.resolve_weights()
    assert called["repo"] == _weights._MODEL_VERSIONS[_weights.DEFAULT_MODEL]["hf_repo"]
