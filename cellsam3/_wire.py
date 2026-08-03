"""Array serialization for the client/server split.

``.npy`` rather than JSON or a bespoke header: it already carries dtype, shape and byte
order, it round-trips uint16 microscopy and int32 label maps exactly, and both ends get it
from numpy with no extra dependency. A 1024x1024 uint16 frame is ~2 MB on the wire.

Deliberately NOT pickle -- ``np.load`` here is called on bytes that arrived over a socket,
and ``allow_pickle=True`` would turn that into arbitrary code execution.
"""

from __future__ import annotations

import io

import numpy as np

CONTENT_TYPE = "application/octet-stream"


def dumps(array: np.ndarray) -> bytes:
    """ndarray -> .npy bytes."""
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(array), allow_pickle=False)
    return buf.getvalue()


def loads(payload: bytes) -> np.ndarray:
    """.npy bytes -> ndarray. Raises ValueError on anything that isn't a plain array."""
    if not payload:
        raise ValueError("empty request body -- expected a .npy-encoded array")
    try:
        return np.load(io.BytesIO(payload), allow_pickle=False)
    except Exception as e:
        raise ValueError(f"body is not a valid .npy array: {e}") from e


def dumps_many(**arrays: np.ndarray) -> bytes:
    """Several named arrays -> .npz bytes.

    Interactive prompting sends a handful of small, differently-shaped arrays together --
    points, their labels, their group ids, boxes -- and npz carries them in one body with the
    same dtype/shape guarantees as npy. Entries whose value is None are dropped, so the
    receiver can simply test for presence.
    """
    buf = io.BytesIO()
    np.savez(buf, **{k: np.ascontiguousarray(v) for k, v in arrays.items() if v is not None})
    return buf.getvalue()


def loads_many(payload: bytes) -> dict:
    """.npz bytes -> {name: ndarray}."""
    if not payload:
        return {}
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception as e:
        raise ValueError(f"body is not a valid .npz archive: {e}") from e
