"""Server and wire-format tests.

Deliberately GPU-free and checkpoint-free: everything here runs on a laptop in CI. The parts
that need a model are covered by loading none and asserting the server says so clearly, which
is the failure mode a user actually hits first.
"""

import numpy as np
import pytest

from cellsam3 import _wire

fastapi = pytest.importorskip("fastapi", reason="needs the [server] extra")
from fastapi.testclient import TestClient  # noqa: E402

from cellsam3.server import create_app  # noqa: E402


@pytest.fixture
def client():
    return TestClient(create_app(weights=None, preload=False))


# --- wire format ---------------------------------------------------------------------
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "int32"])
def test_wire_roundtrip_preserves_dtype_and_shape(dtype):
    a = (np.arange(2 * 3 * 4).reshape(2, 3, 4) % 251).astype(dtype)
    b = _wire.loads(_wire.dumps(a))
    assert b.dtype == a.dtype and b.shape == a.shape
    assert np.array_equal(a, b)


def test_wire_rejects_empty_and_garbage():
    with pytest.raises(ValueError):
        _wire.loads(b"")
    with pytest.raises(ValueError):
        _wire.loads(b"definitely not a npy file")


def test_wire_refuses_pickled_object_arrays():
    """allow_pickle=False on both ends: .npy from a socket must never execute code."""
    with pytest.raises(Exception):
        _wire.dumps(np.array([{"a": 1}], dtype=object))


# --- endpoints -----------------------------------------------------------------------
def test_health_reports_no_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["loaded"] is False
    assert body["busy"] is False


def test_models_lists_registry(client):
    body = client.get("/models").json()
    assert "flagship" in body["registry"]
    assert "cache_dir" in body and isinstance(body["cached"], list)


def test_segment_without_model_is_409_not_500(client):
    """The first thing a user does wrong is segment before loading. Say so precisely."""
    payload = _wire.dumps(np.zeros((32, 32), dtype=np.uint16))
    resp = client.post("/segment", content=payload)
    assert resp.status_code == 409
    assert "no model loaded" in resp.json()["detail"]


def test_segment_rejects_bad_body(client):
    resp = client.post("/segment", content=b"not a npy array")
    assert resp.status_code == 400


def test_segment_rejects_wrong_dimensionality(client):
    payload = _wire.dumps(np.zeros((2, 2, 2, 2), dtype=np.float32))
    resp = client.post("/segment", content=payload)
    assert resp.status_code == 400
    assert "2-D" in resp.json()["detail"]


def test_load_rejects_unresolvable_weights(client):
    resp = client.post("/load", json={"weights": "/nonexistent/checkpoint.pt"})
    assert resp.status_code == 404


def test_empty_weights_keeps_the_resident_checkpoint(client):
    """Regression: the widget's Weights field is empty by default, and /load re-resolved from
    scratch -- discarding the checkpoint the server was started with and going to HuggingFace
    for the unpublished registry default, which 404s. Empty must mean "keep what you have"."""
    from cellsam3 import server

    sentinel = object()
    server._state.update(model=sentinel, weights="/srv/resident.pt", device="cuda")
    try:
        resp = client.post("/load", json={"weights": None})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["weights"] == "/srv/resident.pt"
        assert body["reloaded"] is False
        assert server._state["model"] is sentinel      # untouched
    finally:
        server._state.update(model=None, weights=None, device=None)


def test_unresolvable_weights_message_names_what_is_available(client, monkeypatch, tmp_path):
    """A bare huggingface_hub 404 about a repo the user never named is useless. Say what this
    server actually has."""
    monkeypatch.setenv("CELLSAM3_CACHE", str(tmp_path))
    (tmp_path / "cellsam3_e64_ep524.pt").write_bytes(b"")

    resp = client.post("/load", json={"weights": "/nonexistent/checkpoint.pt"})
    assert resp.status_code == 404
    detail = resp.json()["detail"]
    assert "cellsam3_e64_ep524.pt" in detail
    assert "Pass the full path" in detail


def test_load_can_be_disabled():
    c = TestClient(create_app(weights=None, preload=False, allow_load=False))
    assert c.post("/load", json={"weights": "flagship"}).status_code == 403


def test_segment_params_are_query_not_body(client):
    """Regression: `from __future__ import annotations` made FastAPI treat the Request
    object as a query field, so every POST /segment 422'd. See the note in server.py."""
    spec = create_app(weights=None, preload=False).openapi()
    names = {p["name"] for p in spec["paths"]["/segment"]["post"].get("parameters", [])}
    assert "request" not in names
    assert {"prompt", "cell_diameter", "score_threshold"} <= names


def test_both_nms_knobs_are_exposed_with_split_defaults():
    """The two paths ship different NMS defaults on purpose (0.8 single-tile, 1.01 = off
    tiled). The client cannot know which path the server will take, so both must cross the
    wire, and the server's defaults must match the local ones or remote results silently
    diverge from every recorded benchmark number."""
    spec = create_app(weights=None, preload=False).openapi()
    params = {p["name"]: p for p in spec["paths"]["/segment"]["post"]["parameters"]}
    assert params["nms_iou"]["schema"]["default"] == 0.8
    assert params["tiled_nms_iou"]["schema"]["default"] == 1.01

    import inspect

    from cellsam3.client import RemoteModel

    sig = inspect.signature(RemoteModel.segment)
    assert sig.parameters["nms_iou"].default == 0.8
    assert sig.parameters["tiled_nms_iou"].default == 1.01


# --- bind policy ---------------------------------------------------------------------
# --- client URL handling -------------------------------------------------------------
@pytest.mark.parametrize(
    "given,expected",
    [
        ("http://localhost:8000", "http://localhost:8000"),
        ("localhost:8000", "http://localhost:8000"),        # bare host:port is what people type
        ("http://localhost:8000/", "http://localhost:8000"),
        ("  http://localhost:8000  ", "http://localhost:8000"),
        ("https://example.org:8000", "https://example.org:8000"),   # explicit scheme is kept
    ],
)
def test_remote_model_normalises_url(given, expected):
    from cellsam3.client import RemoteModel

    assert RemoteModel(given).url == expected


def test_https_against_plain_http_server_names_the_scheme():
    """An https:// URL fails the TLS handshake with WRONG_VERSION_NUMBER. requests' SSLError
    subclasses ConnectionError, so without an explicit branch the user is told to check a
    tunnel that is working fine."""
    requests = pytest.importorskip("requests")
    from cellsam3.client import RemoteModel

    m = RemoteModel("https://localhost:8000")
    err = m._wrap_transport(requests.exceptions.SSLError("wrong version number"), "health check")
    assert "http://localhost:8000" in str(err)
    assert "plain HTTP" in str(err)
    assert "tunnel" not in str(err)


def test_run_server_refuses_public_bind_without_flag():
    from cellsam3.server import run_server

    with pytest.raises(SystemExit, match="Refusing to bind"):
        run_server(host="0.0.0.0", port=8000, allow_remote=False)
