"""Inference server: keep the model on the GPU box, keep the UI on the laptop.

    cellsam3 serve --weights /path/to/checkpoint.pt

Only one operation in this package actually needs the GPU -- the ``segment()`` call. Everything
napari does around it (layers, canvas, pan, zoom, frame scrubbing) is local work that X11 or VNC
would otherwise ship over the network frame by frame. This server is the other half of that cut:
it holds the model and answers one request per segmentation, while the viewer runs natively on
the client.

    GET  /health    liveness + which checkpoint is resident + free VRAM
    GET  /models    registry entries and checkpoints already in the local cache
    POST /load      swap the resident checkpoint by path or registry name
    POST /segment   .npy image + params in, .npy int32 label map out

WHY /load MATTERS. It is how "look at a run in progress" works without copying a 3.4 GB
checkpoint to every laptop that wants to see it -- the weights stay next to the GPU and the
client just names one.

BINDING. Defaults to 127.0.0.1. This server has no authentication and ``/load`` reads file paths
off the request, so exposing it on a routable address hands anyone on the network both free GPU
time and a file-existence oracle. Reach it over an SSH tunnel instead::

    ssh -L 8000:localhost:8000 you@gpu-box

Binding anywhere else requires ``--allow-remote``, and is only defensible behind a firewall you
control. See ``docs/server.md``.

CONCURRENCY. One model, one CUDA context, one lock. Requests queue rather than interleave --
two concurrent segmentations on one GPU would at best contend for VRAM and at worst OOM a job
that would have succeeded on its own. Run a single worker.
"""

# THIS MODULE DELIBERATELY DOES NOT USE `from __future__ import annotations`.
#
# FastAPI resolves endpoint annotations at decoration time via typing.get_type_hints, which
# looks them up in the MODULE globals. The fastapi imports and the LoadRequest model live
# inside create_app() -- so that importing this module without the `server` extra raises a
# helpful ImportError instead of a bare ModuleNotFoundError -- and under PEP 563 every
# annotation becomes a string that cannot be resolved from module scope. FastAPI then falls
# back to treating `request: Request` as a *query parameter*, and every POST /segment fails
# with a 422 asking for a missing query field named "request". Adding the future import back
# reintroduces exactly that.
#
# (A comment rather than the module-level string it used to be: the string counted as a
# statement, which made every import below it an E402 lint error.)

import logging
import threading
from typing import Optional

import numpy as np

from cellsam3 import _wire
from cellsam3._device import is_out_of_memory, resolve_device

logger = logging.getLogger(__name__)

MODEL_INPUT = 1008  # keep in sync with cellsam3.model.MODEL_INPUT

# One lock for every GPU touch: /segment and /load both take it. Held for the whole of a
# segmentation, which is the point -- see the CONCURRENCY note above.
_lock = threading.Lock()

_state = {
    "model": None,
    "weights": None,
    "device": None,
}


def _require_fastapi():
    """Fail with an actionable message when the ``server`` extra is missing.

    FastAPI and uvicorn are not base dependencies, so the bare ``ModuleNotFoundError`` names a
    package rather than the extra that installs it.
    """
    try:
        from fastapi import FastAPI  # noqa: F401
    except ImportError as e:  # pragma: no cover - depends on install extras
        raise ImportError(
            "The inference server needs FastAPI and uvicorn, which are not part of the base "
            "install. Add them with:  pip install -e '.[server]'"
        ) from e


def _gpu_stats() -> dict:
    """Accelerator memory for /health, or an empty dict when there is nothing to report.

    Delegates to `_device.memory_info`, which knows that MPS has no free/total to report --
    memory is shared with the rest of the Mac -- and answers with allocated/recommended-max
    instead.
    """
    from cellsam3._device import memory_info

    return memory_info(_state["device"])


def load_into_server(weights: Optional[str], device: str, num_queries: Optional[int] = None):
    """Load a checkpoint and make it the resident model. Takes the GPU lock."""
    from cellsam3 import get_model
    from cellsam3._weights import resolve_weights

    resolved = str(resolve_weights(weights))
    with _lock:
        # Drop the old model first: two 3.4 GB models briefly co-resident is how a swap OOMs a
        # card that has room for either one alone.
        _state["model"] = None
        _free_cuda_cache()
        logger.info("loading %s onto %s", resolved, device)
        _state["model"] = get_model(weights=resolved, device=device, num_queries=num_queries)
        _state["weights"] = resolved
        _state["device"] = device
    return resolved


# Embedding an image costs ~1s; answering a prompt against a live embedding costs ~8ms. That
# ratio is the whole reason clicking feels interactive, so the embedding has to outlive the
# request that made it. Two at a time: each holds the backbone pyramid for a 1008x1008 image,
# a few hundred MB of VRAM, and this GPU is also holding the model.
_MAX_SESSIONS = 2
_sessions: "dict[str, object]" = {}


def _session_put(image_id: str, session) -> None:
    _sessions[image_id] = session
    while len(_sessions) > _MAX_SESSIONS:
        _sessions.pop(next(iter(_sessions)))          # insertion order = oldest first
        _free_cuda_cache()


def _image_id(payload: bytes, preprocess: bool, apply_clahe: bool) -> str:
    """Content address for an embedding. Includes the preprocessing flags, because the same
    pixels preprocessed differently are a different embedding."""
    from hashlib import sha256

    h = sha256(payload)
    h.update(b"|1" if preprocess else b"|0")
    h.update(b"|1" if apply_clahe else b"|0")
    return h.hexdigest()[:32]


def _resolve_only(weights: Optional[str]) -> str:
    """Turn a weights spec into a local path, without loading anything."""
    from cellsam3._weights import resolve_weights

    return str(resolve_weights(weights))


def _resolution_help(requested: Optional[str], exc: Exception) -> str:
    """Explain an unresolvable checkpoint in terms of what this server actually has.

    The default registry entry points at a HuggingFace repo that is not published yet, so the
    unhelpful version of this message is a bare 404 from huggingface_hub about a repository
    the user never asked for and cannot access.
    """
    from cellsam3._weights import _cache_dir

    cache = _cache_dir()
    cached = sorted(p.name for p in cache.glob("*.pt")) if cache.exists() else []

    what = f"{requested!r}" if requested else "the default (no weights given)"
    msg = f"Could not resolve weights from {what}: {type(exc).__name__}: {exc}"
    if cached:
        msg += (f"\n\nCheckpoints already on this server ({cache}): {', '.join(cached)}. "
                f"Pass the full path to one of those.")
    else:
        msg += (f"\n\nNo checkpoints are cached on this server ({cache}) either. The public "
                f"weights are not hosted yet, so a checkpoint path must be given explicitly.")
    if _state["model"] is not None:
        msg += (f"\n\nThe resident checkpoint is unchanged ({_state['weights']}) -- leave the "
                f"weights field empty to keep using it.")
    return msg


def _free_cuda_cache():
    from cellsam3._device import empty_cache

    empty_cache(_state["device"])


def _segment_array(image: np.ndarray, params: dict) -> np.ndarray:
    """Route to segment() or segment_large() exactly as the widget does, then run it.

    The routing decision lives here rather than on the client so that a client carrying no
    torch and no knowledge of MODEL_INPUT still gets the tiled path when it is needed.
    """
    from cellsam3 import segment, segment_large

    model = _state["model"]
    if model is None:
        raise RuntimeError("no model loaded -- POST /load first")

    diameter = params.get("cell_diameter") or None
    kwargs = dict(
        text_prompt=params.get("prompt", "wholecell"),
        cell_diameter=diameter,
        score_threshold=params.get("score_threshold", 0.6),
        preprocess=params.get("preprocess", True),
        apply_clahe=params.get("apply_clahe", True),
    )

    h, w = image.shape[:2]
    zoom = (80.0 / diameter) if diameter else 1.0
    if max(h * zoom, w * zoom) > MODEL_INPUT:
        # (0.8 vs 1.01 = off), and passing the single-tile value through here would make
        # remote results on large images disagree with local ones and with the benchmarks.
        return segment_large(model, image, **kwargs)
    return segment(model, image, **kwargs)


def create_app(weights: Optional[str] = None, device: Optional[str] = None,
               preload: bool = True, allow_load: bool = True):
    """Build the FastAPI app. ``preload`` loads the checkpoint before the first request.

    ``device`` defaults to the best available rather than to "cuda" -- a server started on a
    Mac, or on a box whose GPU is busy elsewhere, should report what it will really use.
    """
    _require_fastapi()
    device = resolve_device(device)
    from fastapi import FastAPI, HTTPException, Query, Request, Response
    from pydantic import BaseModel
    from starlette.concurrency import run_in_threadpool

    app = FastAPI(title="CellSAM3 inference server", version="0.1.0")

    if preload and weights is not None:
        load_into_server(weights, device)

    class LoadRequest(BaseModel):
        weights: Optional[str] = None
        num_queries: Optional[int] = None

    @app.get("/health")
    def health():
        """``GET /health`` -- liveness, resident checkpoint, device, busy flag, free VRAM.

        Cheap and lock-free: it reports ``busy`` from the lock rather than taking it, so a health
        check answers immediately during a long segmentation instead of queueing behind it.
        """
        return {
            "status": "ok",
            "loaded": _state["model"] is not None,
            "weights": _state["weights"],
            "device": _state["device"] or device,
            "busy": _lock.locked(),
            **_gpu_stats(),
        }

    @app.get("/models")
    def models():
        """``GET /models`` -- registry entries plus the checkpoints already in the local cache.

        Lets a client offer real choices without a multi-GB download to find out what is there.
        """
        from cellsam3._weights import _cache_dir, list_models

        cache = _cache_dir()
        cached = (
            [{"name": f.name, "path": str(f), "size_gb": round(f.stat().st_size / 1e9, 2)}
             for f in sorted(cache.glob("*.pt"))]
            if cache.exists() else []
        )
        return {"registry": list_models(), "cached": cached, "cache_dir": str(cache)}

    @app.post("/load")
    async def load(req: LoadRequest):
        """``POST /load`` -- make a checkpoint resident. The file is read SERVER-side.

        An empty ``weights`` with a model already loaded KEEPS it (200, ``reloaded: false``): the
        widget's Weights box is empty by default, and re-resolving from nothing would discard the
        checkpoint the server started with. Resolution and loading are caught separately so a missing
        file is a 404 naming the path, not an opaque 500.
        """
        if not allow_load:
            raise HTTPException(403, "checkpoint swapping is disabled (--no-load)")

        # No weights named + something already resident => KEEP IT. The widget's Weights field
        # is empty by default, and re-resolving from nothing would discard the checkpoint the
        # server was started with and go looking for the registry default on HuggingFace --
        # which is not published yet, so it 404s. "Empty means keep what you have" is also
        # what the widget tooltip and docs/server.md promise.
        if req.weights is None and _state["model"] is not None:
            return {"status": "ok", "weights": _state["weights"],
                    "device": _state["device"], "reloaded": False}

        # Resolution and loading fail for completely different reasons, and collapsing them
        # turns "that checkpoint does not exist" into an opaque 500.
        try:
            resolved = await run_in_threadpool(_resolve_only, req.weights)
        except Exception as e:
            raise HTTPException(404, _resolution_help(req.weights, e)) from e

        try:
            await run_in_threadpool(load_into_server, resolved, device, req.num_queries)
        except Exception as e:
            logger.exception("load failed")
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e
        return {"status": "ok", "weights": resolved, "device": device, "reloaded": True}

    @app.post("/segment")
    async def segment_endpoint(
        request: Request,
        prompt: str = Query("wholecell"),
        cell_diameter: Optional[float] = Query(None),
        score_threshold: float = Query(0.6),
        preprocess: bool = Query(True),
        apply_clahe: bool = Query(True),
    ):
        """``POST /segment`` -- .npy image in, .npy int32 label map out.

        Parameters ride as query args so the body stays a single clean array. The GPU call runs in a
        threadpool under the global lock, keeping the event loop free to answer ``/health`` while a
        segmentation is in flight. OOM is reported as 507, not 500 -- it is a capacity condition the
        client can retry, not a bug.
        """
        body = await request.body()
        try:
            image = _wire.loads(body)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

        if image.ndim not in (2, 3):
            raise HTTPException(
                400, f"expected a 2-D (H,W) or 3-D (H,W,C) frame, got shape {image.shape}"
            )

        params = dict(prompt=prompt, cell_diameter=cell_diameter,
                      score_threshold=score_threshold,
                      preprocess=preprocess, apply_clahe=apply_clahe)

        def _work():
            with _lock:
                return _segment_array(image, params)

        try:
            labels = await run_in_threadpool(_work)
        except RuntimeError as e:
            # "no model loaded" is the caller's problem; a CUDA OOM is worth saying plainly
            # rather than returning a bare 500 the widget can only render as "Error".
            msg = str(e)
            if "no model loaded" in msg:
                raise HTTPException(409, msg) from e
            if is_out_of_memory(e):
                _free_cuda_cache()
                raise HTTPException(
                    507, f"{_state['device']} out of memory on the server. Try a smaller "
                         "frame, or set cell_diameter so the image is not upscaled past what "
                         "the device holds."
                ) from e
            logger.exception("segmentation failed")
            raise HTTPException(500, f"{type(e).__name__}: {msg}") from e
        except Exception as e:
            logger.exception("segmentation failed")
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e

        return Response(content=_wire.dumps(np.asarray(labels, dtype=np.int32)),
                        media_type=_wire.CONTENT_TYPE)

    # -- interactive prompting ------------------------------------------------------
    @app.post("/embed")
    async def embed(
        request: Request,
        preprocess: bool = Query(True),
        apply_clahe: bool = Query(True),
    ):
        """Embed an image once and keep it. Returns an id to prompt against."""
        body = await request.body()
        try:
            image = _wire.loads(body)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

        image_id = _image_id(body, preprocess, apply_clahe)
        if image_id in _sessions:
            return {"image_id": image_id, "cached": True}

        def _work():
            from cellsam3.model import InteractiveSession

            model = _state["model"]
            if model is None:
                raise RuntimeError("no model loaded -- POST /load first")
            with _lock:
                return InteractiveSession(model, image, preprocess=preprocess,
                                          apply_clahe=apply_clahe)

        try:
            session = await run_in_threadpool(_work)
        except RuntimeError as e:
            if "no model loaded" in str(e):
                raise HTTPException(409, str(e)) from e
            raise HTTPException(_oom_or_500(e), _oom_detail(e)) from e
        except Exception as e:
            logger.exception("embed failed")
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e

        _session_put(image_id, session)
        return {"image_id": image_id, "cached": False}

    @app.post("/prompt")
    async def prompt(
        request: Request,
        image_id: str = Query(...),
        min_area: int = Query(0),
    ):
        """Click/box prompts against an embedding from /embed -> .npy int32 labels.

        409 means the embedding is gone (evicted, or the server restarted). That is a normal
        outcome, not an error the user should see: the client re-embeds and retries.
        """
        session = _sessions.get(image_id)
        if session is None:
            raise HTTPException(
                409, f"no embedding for image_id {image_id!r} -- POST /embed again "
                     f"(only the {_MAX_SESSIONS} most recent images are kept)")

        try:
            arrays = _wire.loads_many(await request.body())
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if "points" not in arrays and "boxes" not in arrays:
            raise HTTPException(400, "no prompts given: send `points` and/or `boxes`")

        def _work():
            with _lock:
                return session.predict(
                    points=arrays.get("points"),
                    point_labels=arrays.get("point_labels"),
                    point_groups=arrays.get("point_groups"),
                    boxes=arrays.get("boxes"),
                    min_area=min_area,
                )

        try:
            labels = await run_in_threadpool(_work)
        except Exception as e:
            logger.exception("prompt failed")
            raise HTTPException(_oom_or_500(e), _oom_detail(e)) from e

        return Response(content=_wire.dumps(np.asarray(labels, dtype=np.int32)),
                        media_type=_wire.CONTENT_TYPE)

    return app


def _oom_or_500(exc: Exception) -> int:
    return 507 if is_out_of_memory(exc) else 500


def _oom_detail(exc: Exception) -> str:
    """Explain a failure, turning CUDA OOM into a message that names the cause and the check."""
    if is_out_of_memory(exc):
        _free_cuda_cache()
        return (f"{_state['device']} out of memory on the server. Another job may be "
                f"running -- check GET /health for free memory.")
    return f"{type(exc).__name__}: {exc}"


def run_server(host: str = "127.0.0.1", port: int = 8000, weights: Optional[str] = None,
               device: Optional[str] = None, allow_remote: bool = False,
               allow_load: bool = True):
    """Start the server. Refuses a routable bind address unless explicitly allowed."""
    # BEFORE ANY IMPORT. This check used to sit below `import uvicorn`, so on a machine where
    # the `server` extra was half-installed the refusal never ran -- you got
    # `ModuleNotFoundError: uvicorn` instead. A guard that only fires when the rest of the
    # environment is already correct is not a guard.
    if host not in ("127.0.0.1", "localhost", "::1") and not allow_remote:
        raise SystemExit(
            f"Refusing to bind {host}: this server has no authentication and /load reads file "
            f"paths from the request. Use an SSH tunnel instead:\n\n"
            f"    ssh -L {port}:localhost:{port} you@$(hostname)\n\n"
            f"and leave the server on 127.0.0.1. Pass --allow-remote to override."
        )

    _require_fastapi()
    import uvicorn

    app = create_app(weights=weights, device=device, preload=weights is not None,
                     allow_load=allow_load)
    # One worker on purpose -- see the CONCURRENCY note in the module docstring.
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")
