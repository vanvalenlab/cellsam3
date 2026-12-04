"""Weight resolution and local caching for CellSAM3 checkpoints.

``resolve_weights()`` turns a local file path, a ``hf://<owner>/<repo>/<file>`` URI,
an ``https://`` URL, or a manifest alias (``"image"``, ``"video"``, ``"lineage"``)
into a local ``Path`` ready for ``torch.load``.

Resolution order:
    1. A path that already exists on local disk always wins without network access.
    2. ``hf://<owner>/<repo>/<filename>`` downloads via ``huggingface_hub``.
    3. ``http://`` or ``https://`` streams to a ``.part`` file and renames atomically.
    4. Known manifest aliases (``"image"``, ``"video"``, ``"lineage"`` and their
       canonical filenames) resolve against ``deploy_manifest.json`` (default repo
       ``vanvalenlab/cellsam3``, overridable via ``CELLSAM3_HF_REPO``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import urllib.parse
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

DEFAULT_HF_REPO = "vanvalenlab/cellsam3"
_RHEL_CA_BUNDLE = "/etc/pki/tls/certs/ca-bundle.crt"

_KIND_ENV = {
    "image": "CELLSAM3_WEIGHTS",
    "weights": "CELLSAM3_VIDEO_WEIGHTS",
    "lineage": "CELLSAM3_LINEAGE_WEIGHTS",
}

_ALIASES = {
    "default": "image",
    "image": "image",
    "segment": "image",
    "cellsam3.pt": "image",
    "video": "weights",
    "weights": "weights",
    "track": "weights",
    "cellsam3_video.pt": "weights",
    "lineage": "lineage",
    "cellsam3_lineage.pt": "lineage",
}

_ROLE_NAMES = frozenset({"default", "image", "segment", "video", "weights", "track", "lineage"})


def cache_dir() -> Path:
    """Directory where downloaded checkpoints are cached (``CELLSAM3_CACHE`` overrides)."""
    env = os.environ.get("CELLSAM3_CACHE")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "cellsam3"


def sha256_file(path: Union[str, os.PathLike], chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 hex digest."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _manifest_checkpoints() -> dict:
    data = json.loads((resources.files("cellsam3") / "deploy_manifest.json").read_text())
    return data.get("checkpoints", {})


def _ensure_ssl_certs() -> None:
    """Use the RHEL/HPC system CA bundle when SSL_CERT_FILE / REQUESTS_CA_BUNDLE are unset."""
    if os.path.exists(_RHEL_CA_BUNDLE):
        os.environ.setdefault("SSL_CERT_FILE", _RHEL_CA_BUNDLE)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", _RHEL_CA_BUNDLE)


def _source_sidecar(path: Path) -> Path:
    return path.with_name(f".{path.name}.source")


def _cached(
    path: Path,
    expected_sha256: Optional[str],
    expected_source: Optional[str] = None,
) -> bool:
    if not path.is_file():
        return False
    if expected_source is not None:
        sidecar = _source_sidecar(path)
        if sidecar.is_file():
            if sidecar.read_text().strip() != expected_source:
                return False
        elif not expected_sha256:
            return False
    if not expected_sha256:
        return True
    actual = sha256_file(path)
    if actual == expected_sha256:
        return True
    logger.warning("cached %s failed sha256 check (%s != %s); re-downloading", path, actual[:12], expected_sha256[:12])
    return False


def _fetch_hf(repo_id: str, filename: str, dest_dir: Path, revision: str | None = None) -> Path:
    _ensure_ssl_certs()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            "Downloading weights from Hugging Face Hub requires `huggingface_hub`:\n"
            "    pip install 'cellsam3[hf]'   # or: pip install huggingface_hub\n"
            "Alternatively download the file manually and pass its local path."
        ) from e

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s/%s -> %s", repo_id, filename, dest_dir)
    out = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest_dir),
        revision=revision,
        token=os.environ.get("HF_TOKEN") or None,
    )
    return Path(out)


def _fetch_url(url: str, dest: Path) -> Path:
    _ensure_ssl_certs()
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s -> %s", url, dest)
    fd, part_name = tempfile.mkstemp(
        dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".part"
    )
    part = Path(part_name)
    try:
        with os.fdopen(fd, "wb") as fh, urllib.request.urlopen(url, timeout=60) as resp:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest


def resolve_weights(
    source: Optional[Union[str, os.PathLike]] = None,
    *,
    kind: str = "image",
) -> Path:
    """Resolve ``source`` to an existing local checkpoint ``Path``, downloading if needed."""
    canonical_kind = _ALIASES.get(kind, kind)
    if source is None:
        env_var = _KIND_ENV.get(canonical_kind)
        env_val = os.environ.get(env_var) if env_var else None
        if env_val:
            return resolve_weights(env_val, kind=canonical_kind)
        source = canonical_kind

    s = str(source).strip()
    if not s:
        raise ValueError("empty checkpoint source")

    # 1. Existing local file always wins without touching the network or cache.
    candidate = Path(s).expanduser()
    if candidate.exists():
        return candidate

    # Role names ("image", "video", "lineage", "default") honor their env var override first.
    if s in _ROLE_NAMES:
        target = _ALIASES[s]
        env_var = _KIND_ENV.get(target)
        env_val = os.environ.get(env_var) if env_var else None
        if env_val and env_val != s:
            return resolve_weights(env_val, kind=target)

    cdir = cache_dir()

    # 2. Explicit hf://<owner>/<repo>/<filename>
    if s.startswith("hf://"):
        rest = s[len("hf://") :]
        parts = [p for p in rest.split("/") if p]
        if len(parts) < 3:
            raise ValueError(
                f"malformed Hugging Face URI {s!r}; expected hf://<owner>/<repo>/<filename>"
            )
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
        dest_root = (
            cdir
            if repo_id == DEFAULT_HF_REPO
            else (cdir / "hf" / parts[0] / parts[1])
        )
        dest = dest_root / filename
        if dest.is_file():
            return dest
        return _fetch_hf(repo_id, filename, dest_root)

    # 3. Direct HTTP(S) URL
    if s.startswith(("http://", "https://")):
        parsed = urllib.parse.urlsplit(s)
        basename = parsed.path.rsplit("/", 1)[-1] or "checkpoint.pt"
        base_url = urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, "", "")
        )
        url_key = hashlib.sha256(base_url.encode()).hexdigest()[:12]
        dest = cdir / "url" / url_key / basename
        if dest.is_file():
            return dest
        return _fetch_url(s, dest)

    # 4. Known manifest key or filename alias
    if s in _ALIASES:
        key = _ALIASES[s]
        ckpts = _manifest_checkpoints()
        entry = ckpts.get(key, {})
        custom_repo = os.environ.get("CELLSAM3_HF_REPO")
        repo_id = custom_repo or entry.get("hf_repo") or DEFAULT_HF_REPO
        filename = entry.get("file")
        if not filename:
            raise FileNotFoundError(f"manifest entry {key!r} defines no filename")
        expected_sha = None if custom_repo else entry.get("sha256")
        dest = cdir / filename
        if _cached(dest, expected_sha, expected_source=repo_id if custom_repo else None):
            return dest
        try:
            revision = None if custom_repo else entry.get("hf_revision")
            downloaded = _fetch_hf(repo_id, filename, cdir, revision)
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) != 404:
                raise
            raise FileNotFoundError(
                f"Checkpoint {repo_id}/{filename} was unavailable. Pass its local .pt path "
                f"or set {_KIND_ENV[key]} to that path."
            ) from exc
        if expected_sha:
            actual = sha256_file(downloaded)
            if actual != expected_sha:
                downloaded.unlink(missing_ok=True)
                raise RuntimeError(
                    f"downloaded {downloaded} failed sha256 check: expected {expected_sha}, got {actual}"
                )
        try:
            _source_sidecar(downloaded).write_text(repo_id + "\n")
        except OSError:
            pass
        return downloaded

    raise FileNotFoundError(
        f"checkpoint not found: {s!r} (not a local file, hf:// URI, https:// URL, "
        f"or known alias in {sorted(_ROLE_NAMES)})"
    )
