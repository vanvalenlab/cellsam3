"""Client for a remote CellSAM3 inference server.

    from cellsam3.client import RemoteModel

    model = RemoteModel("http://localhost:8000")
    model.load("/scratch/experiments/e64/checkpoints/best.pt")   # weights stay on the server
    labels = model.segment(image, cell_diameter=40)

Deliberately depends on nothing heavier than numpy and requests, both already base
dependencies. A laptop running the viewer needs no torch, no SAM 3 and no checkpoint --
which is the entire point of the split.

TIMEOUTS ARE NOT OPTIONAL HERE. A napari worker thread blocked on a socket with no deadline
is indistinguishable to the user from a slow segmentation, and the widget's Cancel button
cannot interrupt a blocking read. Connect fails fast; the read deadline is generous because a
tiled 4k frame legitimately takes minutes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from cellsam3 import _wire

DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 900.0


class RemoteError(RuntimeError):
    """A server-side failure, carrying the server's own message where there is one."""


class RemoteModel:
    """Handle on a model resident in a ``cellsam3 serve`` process.

    Duck-types as "the model" for the napari widget: it is the object the widget holds and
    calls, so the local and remote paths differ in one branch rather than throughout.
    """

    def __init__(self, url: str, connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
                 read_timeout: float = DEFAULT_READ_TIMEOUT):
        url = url.strip()
        # A bare "localhost:8000" is what people type, and requests reads the "localhost"
        # as a scheme. Default to http, which is the only thing `cellsam3 serve` speaks.
        if "://" not in url:
            url = f"http://{url}"
        self.url = url.rstrip("/")
        self.timeout = (connect_timeout, read_timeout)

    # -- plumbing ---------------------------------------------------------------------
    def _session(self):
        import requests

        return requests

    def _raise_for(self, resp, what: str):
        if resp.ok:
            return
        detail = None
        try:
            detail = resp.json().get("detail")
        except Exception:
            detail = (resp.text or "").strip()[:300] or None
        raise RemoteError(f"{what} failed [{resp.status_code}]: {detail or resp.reason}")

    def _wrap_transport(self, exc, what: str) -> RemoteError:
        import requests

        if isinstance(exc, requests.exceptions.ConnectTimeout):
            return RemoteError(f"{what}: timed out connecting to {self.url}. Is the server "
                               f"running, and is the SSH tunnel up?")
        if isinstance(exc, requests.exceptions.ReadTimeout):
            return RemoteError(f"{what}: server accepted the request but did not answer within "
                               f"{self.timeout[1]:.0f}s. It may still be working -- check "
                               f"GET {self.url}/health.")
        # MUST precede ConnectionError: requests' SSLError is a subclass of it, and the generic
        # "check the tunnel" message sends you debugging a tunnel that is working fine. A TLS
        # handshake against a plain-HTTP server fails with WRONG_VERSION_NUMBER, which names
        # neither the scheme nor the fix.
        if isinstance(exc, requests.exceptions.SSLError):
            return RemoteError(
                f"{what}: TLS handshake failed against {self.url}. `cellsam3 serve` speaks "
                f"plain HTTP and has no certificate, so an https:// URL cannot work. Use "
                f"{self.url.replace('https://', 'http://', 1)} instead."
            )
        if isinstance(exc, requests.exceptions.ConnectionError):
            return RemoteError(f"{what}: cannot reach {self.url}. Check the tunnel "
                               f"(ssh -L {self._port()}:localhost:{self._port()} ...).")
        return RemoteError(f"{what}: {type(exc).__name__}: {exc}")

    def _port(self) -> str:
        tail = self.url.rsplit(":", 1)[-1]
        return tail.split("/")[0] if tail.isdigit() or tail.split("/")[0].isdigit() else "8000"

    # -- endpoints --------------------------------------------------------------------
    def health(self) -> dict:
        requests = self._session()
        try:
            resp = requests.get(f"{self.url}/health", timeout=(self.timeout[0], 15))
        except Exception as e:
            raise self._wrap_transport(e, "health check") from e
        self._raise_for(resp, "health check")
        return resp.json()

    def models(self) -> dict:
        requests = self._session()
        try:
            resp = requests.get(f"{self.url}/models", timeout=(self.timeout[0], 30))
        except Exception as e:
            raise self._wrap_transport(e, "listing models") from e
        self._raise_for(resp, "listing models")
        return resp.json()

    def load(self, weights: Optional[str] = None, num_queries: Optional[int] = None) -> dict:
        """Ask the server to make ``weights`` resident. The file is read server-side."""
        requests = self._session()
        payload = {"weights": weights, "num_queries": num_queries}
        try:
            resp = requests.post(f"{self.url}/load", json=payload, timeout=self.timeout)
        except Exception as e:
            raise self._wrap_transport(e, "loading model") from e
        self._raise_for(resp, "loading model")
        return resp.json()

    def segment(self, image: np.ndarray, text_prompt: str = "wholecell",
                cell_diameter: Optional[float] = None, score_threshold: float = 0.6,
                nms_iou: float = 0.8, tiled_nms_iou: float = 1.01,
                preprocess: bool = True, apply_clahe: bool = True) -> np.ndarray:
        """Segment one frame remotely. Signature mirrors ``cellsam3.segment``.

        Whether the server tiles is its decision, not ours -- it is the side that knows the
        model input size. One image up, one label map down.

        Both NMS knobs are sent because the client cannot know which path the server will
        take: ``nms_iou`` (default 0.8) applies if the frame fits one tile, ``tiled_nms_iou``
        (default 1.01 = off) if it does not. Those are the same defaults the local path uses,
        so a remote call and a local call on the same frame agree.
        """
        requests = self._session()
        params = {
            "prompt": text_prompt,
            "score_threshold": score_threshold,
            "nms_iou": nms_iou,
            "tiled_nms_iou": tiled_nms_iou,
            "preprocess": str(bool(preprocess)).lower(),
            "apply_clahe": str(bool(apply_clahe)).lower(),
        }
        if cell_diameter:
            params["cell_diameter"] = cell_diameter

        try:
            resp = requests.post(
                f"{self.url}/segment",
                params=params,
                data=_wire.dumps(np.asarray(image)),
                headers={"Content-Type": _wire.CONTENT_TYPE},
                timeout=self.timeout,
            )
        except Exception as e:
            raise self._wrap_transport(e, "segmentation") from e
        self._raise_for(resp, "segmentation")
        return _wire.loads(resp.content)

    def interactive(self, image: np.ndarray, preprocess: bool = True,
                    apply_clahe: bool = True) -> "RemoteInteractiveSession":
        """Embed an image on the server and return a handle to prompt against."""
        return RemoteInteractiveSession(self, image, preprocess=preprocess,
                                        apply_clahe=apply_clahe)

    def _embed(self, image: np.ndarray, preprocess: bool, apply_clahe: bool) -> str:
        requests = self._session()
        try:
            resp = requests.post(
                f"{self.url}/embed",
                params={"preprocess": str(bool(preprocess)).lower(),
                        "apply_clahe": str(bool(apply_clahe)).lower()},
                data=_wire.dumps(np.asarray(image)),
                headers={"Content-Type": _wire.CONTENT_TYPE},
                timeout=self.timeout,
            )
        except Exception as e:
            raise self._wrap_transport(e, "embedding image") from e
        self._raise_for(resp, "embedding image")
        return resp.json()["image_id"]

    def __repr__(self):  # pragma: no cover - cosmetic
        return f"RemoteModel({self.url!r})"


class RemoteInteractiveSession:
    """Server-side embedding, prompted from here. Mirrors ``cellsam3.InteractiveSession``.

    The image crosses the network once, at construction. Each prompt afterwards sends only
    coordinates -- a few hundred bytes -- so clicking stays responsive even on a slow link
    with a large image.
    """

    def __init__(self, remote: RemoteModel, image: np.ndarray, preprocess: bool = True,
                 apply_clahe: bool = True):
        self._remote = remote
        self._image = np.asarray(image)
        self._preprocess = preprocess
        self._apply_clahe = apply_clahe
        self.shape = self._image.shape[:2]
        self.image_id = remote._embed(self._image, preprocess, apply_clahe)

    def predict(self, points=None, point_labels=None, point_groups=None, boxes=None,
                min_area: int = 0) -> np.ndarray:
        try:
            return self._prompt(points, point_labels, point_groups, boxes, min_area)
        except RemoteError as e:
            # The server keeps only the few most recent embeddings, and it may have been
            # restarted. Re-embedding is the correct response and is invisible to the user --
            # surfacing "409" here would just teach them to click twice.
            if "no embedding for image_id" not in str(e):
                raise
            self.image_id = self._remote._embed(self._image, self._preprocess,
                                                self._apply_clahe)
            return self._prompt(points, point_labels, point_groups, boxes, min_area)

    def _prompt(self, points, point_labels, point_groups, boxes, min_area):
        import requests

        payload = _wire.dumps_many(
            points=None if points is None else np.asarray(points, dtype=np.float32),
            point_labels=None if point_labels is None else np.asarray(point_labels,
                                                                      dtype=np.int32),
            point_groups=None if point_groups is None else np.asarray(point_groups,
                                                                      dtype=np.int64),
            boxes=None if boxes is None else np.asarray(boxes, dtype=np.float32),
        )
        try:
            resp = requests.post(
                f"{self._remote.url}/prompt",
                params={"image_id": self.image_id, "min_area": min_area},
                data=payload,
                headers={"Content-Type": _wire.CONTENT_TYPE},
                timeout=self._remote.timeout,
            )
        except Exception as e:
            raise self._remote._wrap_transport(e, "prompting") from e
        self._remote._raise_for(resp, "prompting")
        return _wire.loads(resp.content)
