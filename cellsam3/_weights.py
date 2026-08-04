"""Weight resolution and caching.

One entry point -- ``resolve_weights()`` -- turns whatever the user has (nothing,
a local file, a HuggingFace repo, a URL) into a local ``Path`` to a checkpoint,
downloading and caching as needed.

    resolve_weights()                                  # the default release model
    resolve_weights("/scratch/best.pt")                # local file, used as-is
    resolve_weights("hf://vanvalenlab/cellsam3/flagship.pt")
    resolve_weights("https://example.org/flagship.pt")

BACKENDS. Four are recognised; the source string picks between them:

    local     a path that exists on disk               -> returned unchanged
    hf://     HuggingFace Hub repo + filename          -> huggingface_hub
    https://  any direct URL                           -> streamed download
    <name>    a key in _MODEL_VERSIONS below           -> that entry's backend

DEEPCELL IS DELIBERATELY NOT WIRED UP YET. The final home for these weights is
users.deepcell.org, which is token-gated and returns a presigned URL -- the same
flow cellSAM implements in ``cellSAM/_auth.py``. ``_fetch_deepcell`` below is a
stub with that call shape, and ``_MODEL_VERSIONS`` carries the ``asset_key`` /
``asset_hash`` fields the deepcell API expects, so switching over is filling in
one function and flipping one ``backend`` string -- not a refactor. Until then,
point ``CELLSAM3_WEIGHTS`` at HuggingFace or a URL.

CACHE. ``~/.deepcell/models/cellsam3/`` by default (matching cellSAM, so a
machine with both packages has one models directory). Override with
``CELLSAM3_CACHE``. A cached file whose md5 matches ``asset_hash`` is reused
without a network round-trip; a mismatch re-downloads.
"""

from __future__ import annotations

import logging
import os
from hashlib import md5
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# --- Model registry ----------------------------------------------------------------------
# Shaped like cellSAM's `_auth._model_versions` so the deepcell backend drops in unchanged.
# `asset_key` is the deepcell S3 key (unused until that backend lands); `asset_hash` is the
# md5 used for cache validation and is backend-independent -- fill it in once the file that
# ships is final, and leave it None while checkpoints are still moving.
_MODEL_VERSIONS = {
    "flagship": {
        "backend": "hf",  # -> "deepcell" once the weights are uploaded there
        # HuggingFace: set to the repo you push test weights to.
        "hf_repo": os.environ.get("CELLSAM3_HF_REPO", "vanvalenlab/cellsam3"),
        "hf_filename": os.environ.get("CELLSAM3_HF_FILE", "cellsam3_flagship.pt"),
        # deepcell (not yet live) -- see _fetch_deepcell.
        "asset_key": "models/cellsam3/cellsam3_flagship.pt",
        "asset_hash": None,  # md5, set once the released file is frozen
        "description": "CellSAM3 flagship, 0.902 macro F1@0.5 on the held-out val set.",
    },
}

DEFAULT_MODEL = "flagship"


def _cache_dir() -> Path:
    """Where downloaded checkpoints live. ``CELLSAM3_CACHE`` overrides.

    Defaults to ``<repo>/weights/`` -- alongside the code rather than in a
    hidden per-user directory, so a checkout is self-contained and the
    checkpoint is visible next to what uses it.

    Note this is NOT how the file gets shared: ``.gitignore`` excludes ``*.pt``
    and ``*.safetensors``, and GitHub rejects pushes over 100 MB regardless, so
    a 3.2 GB checkpoint cannot travel with the repo. It has to move out of band
    -- Hugging Face, deepcell, Globus, or scp. See docs/weights.md.

    Falls back to the old ``~/.deepcell/models/cellsam3`` location when the repo
    directory is not writable (an installed wheel, a read-only mount), so a
    pip-installed copy still works.
    """
    env = os.environ.get("CELLSAM3_CACHE")
    if env:
        return Path(env).expanduser()

    repo_weights = Path(__file__).resolve().parent.parent / "weights"
    try:
        repo_weights.mkdir(parents=True, exist_ok=True)
        if os.access(repo_weights, os.W_OK):
            return repo_weights
    except OSError:
        pass
    return Path.home() / ".deepcell" / "models" / "cellsam3"


def _md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Streaming md5. These files are ~5 GB -- never read one into memory whole."""
    hasher = md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _cached(path: Path, file_hash: Optional[str]) -> bool:
    """True if `path` is a usable cache hit.

    With no `file_hash` recorded we accept any existing file: during testing the checkpoint
    changes faster than anyone will update a hash, and demanding one would make the cache
    useless exactly when it is most wanted. Delete the file (or set CELLSAM3_CACHE elsewhere)
    to force a re-download.
    """
    if not path.exists():
        return False
    if file_hash is None:
        logger.info("using cached %s (no hash recorded -- not verified)", path)
        return True
    if _md5(path) == file_hash:
        logger.info("using cached %s (md5 ok)", path)
        return True
    logger.warning("%s failed md5 check -- re-downloading", path)
    return False


# --- Backends ----------------------------------------------------------------------------
def _fetch_url(url: str, dest: Path) -> Path:
    """Stream a direct URL to `dest`, with a progress bar when tqdm is around."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    logger.info("downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=30) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0)) or None
        try:
            from tqdm import tqdm

            bar = tqdm(total=total, unit="B", unit_scale=True, desc=dest.name)
        except ImportError:
            bar = None
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                if bar is not None:
                    bar.update(len(chunk))
        if bar is not None:
            bar.close()

    # Rename only after a complete download: an interrupted transfer must not leave something
    # at the final path that `_cached` would then happily hand to torch.load.
    tmp.rename(dest)
    return dest


def _fetch_hf(repo: str, filename: str, dest_dir: Path) -> Path:
    """Pull `filename` from a HuggingFace repo.

    Uses hf_hub_download, which does its own caching, resumption and (for private repos)
    token handling -- all things worth not reimplementing. `local_dir` puts the real file in
    our cache dir rather than leaving a symlink into ~/.cache/huggingface, so the returned
    path stays valid if the HF cache is cleared.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            "Downloading weights from HuggingFace needs `huggingface_hub`:\n"
            "    pip install huggingface_hub\n"
            "Alternatively pass a local path or an https:// URL."
        ) from e

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s/%s from HuggingFace", repo, filename)
    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=str(dest_dir),
            token=os.environ.get("HF_TOKEN"),  # needed only while the repo is private
        )
    )


def _fetch_deepcell(asset_key: str, dest: Path, file_hash: Optional[str] = None) -> Path:
    """NOT YET IMPLEMENTED -- placeholder for the users.deepcell.org backend.

    The flow, once the weights are uploaded (cellSAM's `_auth.fetch_data` is the reference
    implementation, and it is a good one -- port it rather than reinvent):

        1. read DEEPCELL_ACCESS_TOKEN from the environment
        2. POST {"s3_key": asset_key} to https://users.deepcell.org/api/getData/
           with header X-Api-Key: <token>
        3. the response carries a presigned "url" and a human-readable "size"
        4. stream that url to `dest` (i.e. hand it to _fetch_url)
        5. verify against `file_hash`

    Kept as an explicit stub rather than silently absent so that flipping a registry entry's
    `backend` to "deepcell" fails loudly and locally instead of at some later import.
    """
    raise NotImplementedError(
        "The deepcell weights backend is not wired up yet -- the CellSAM3 weights have not "
        "been uploaded to users.deepcell.org.\n"
        "For now, fetch weights from HuggingFace or a URL:\n"
        "    export CELLSAM3_WEIGHTS=hf://<user>/<repo>/<file.pt>\n"
        "    export CELLSAM3_WEIGHTS=https://.../cellsam3_flagship.pt\n"
        "    export CELLSAM3_WEIGHTS=/path/to/local/checkpoint.pt\n"
        "See cellsam3/_weights.py:_fetch_deepcell for the implementation sketch."
    )


# --- Public entry point ------------------------------------------------------------------
def resolve_weights(source: Optional[str] = None) -> Path:
    """Return a local path to a CellSAM3 checkpoint, downloading it if necessary.

    Parameters
    ----------
    source : str, optional
        One of: a local path; ``hf://repo_id/filename``; an ``https://`` URL; or a key in
        ``_MODEL_VERSIONS``. When omitted, falls back to the ``CELLSAM3_WEIGHTS`` environment
        variable, then to the default registry entry.

    Returns
    -------
    pathlib.Path
        A checkpoint on local disk, ready for ``torch.load``.
    """
    if source is None:
        source = os.environ.get("CELLSAM3_WEIGHTS") or DEFAULT_MODEL

    # Local path wins over everything -- this is the mid-training-checkpoint case, and it must
    # never be second-guessed by the registry or the network.
    candidate = Path(source).expanduser()
    if candidate.exists():
        return candidate

    cache = _cache_dir()

    if source.startswith("hf://"):
        rest = source[len("hf://"):]
        parts = rest.split("/")
        if len(parts) < 3:
            raise ValueError(
                f"Malformed HuggingFace source {source!r}. "
                "Expected hf://<owner>/<repo>/<filename>, e.g. "
                "hf://vanvalenlab/cellsam3/cellsam3_flagship.pt"
            )
        repo, filename = "/".join(parts[:2]), "/".join(parts[2:])
        dest = cache / filename.rsplit("/", 1)[-1]
        if _cached(dest, None):
            return dest
        return _fetch_hf(repo, filename, cache)

    if source.startswith(("http://", "https://")):
        dest = cache / source.rsplit("/", 1)[-1]
        if _cached(dest, None):
            return dest
        return _fetch_url(source, dest)

    if source in _MODEL_VERSIONS:
        record = _MODEL_VERSIONS[source]
        backend = record["backend"]

        if backend == "hf":
            # Check the cache before the network, as the https:// branch already does.
            # Without this every run makes a Hub round-trip: on the default entry, whose
            # repo is not published yet, that means a 404 traceback on a machine that has
            # the checkpoint sitting right there -- and it makes offline use impossible.
            dest = cache / record["hf_filename"].rsplit("/", 1)[-1]
            if _cached(dest, record.get("asset_hash")):
                return dest
            return _fetch_hf(record["hf_repo"], record["hf_filename"], cache)

        if backend == "deepcell":
            dest = cache / Path(record["asset_key"]).name
            if _cached(dest, record["asset_hash"]):
                return dest
            return _fetch_deepcell(record["asset_key"], dest, record["asset_hash"])

        if backend == "url":
            dest = cache / record["url"].rsplit("/", 1)[-1]
            if _cached(dest, record["asset_hash"]):
                return dest
            return _fetch_url(record["url"], dest)

        raise ValueError(f"Unknown backend {backend!r} for model {source!r}")

    raise FileNotFoundError(
        f"Could not resolve weights from {source!r}.\n"
        f"It is not a local file, not an hf:// or https:// URL, and not one of the known "
        f"models {list(_MODEL_VERSIONS)}.\n"
        "Set CELLSAM3_WEIGHTS, or pass weights=<path> explicitly."
    )


def list_models() -> dict:
    """The registry, for CLI listing and the napari model dropdown."""
    return {k: v.get("description", "") for k, v in _MODEL_VERSIONS.items()}
