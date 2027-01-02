# SPDX-License-Identifier: LGPL-3.0-or-later
"""Download named pretrained models and verify their cached weights."""

import hashlib
import http.client
import logging
import shutil
import urllib.request
from pathlib import (
    Path,
)

from deepmd.files.publication import (
    staged_file_path,
)
from deepmd.pretrained.registry import (
    DEFAULT_CACHE_PATH,
    EMPTY_REGISTRY_MESSAGE,
    MODEL_REGISTRY,
    available_model_names,
)

log = logging.getLogger(__name__)
DOWNLOAD_TIMEOUT_SECONDS = 120


class _HTTPSOnly(urllib.request.BaseHandler):
    """Check the protocol before opening a mirror or following a redirect."""

    def default_open(self, req: urllib.request.Request) -> None:
        if req.type != "https":
            raise ValueError(f"Expected an HTTPS download, got {req.type!r}.")


def _sha256sum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_path(model_name: str, cache_dir: Path | None = None) -> Path:
    """Resolve a registered model's cache path without accessing the network."""
    model_info = MODEL_REGISTRY.get(model_name)
    if model_info is None:
        available = ", ".join(available_model_names())
        if not available:
            raise ValueError(EMPTY_REGISTRY_MESSAGE)
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")

    filename = model_info["filename"]
    if Path(filename).name != filename or Path(filename).suffix != ".pt":
        raise ValueError(f"Expected a .pt cache filename, got {filename!r}.")
    for name, other in MODEL_REGISTRY.items():
        if name != model_name and filename.casefold() == other["filename"].casefold():
            raise ValueError(
                f"Models {model_name!r} and {name!r} share cache filename {filename!r}."
            )
    if cache_dir is None:
        cache_dir = Path(DEFAULT_CACHE_PATH).expanduser()
    return cache_dir / filename


def download_model(model_name: str, *, cache_dir: Path | None = None) -> Path:
    """Reuse verified weights or download them from the registered HTTPS mirrors.

    The cache entry remains untouched until the complete staged file matches
    the SHA-256 digest of the registered release.
    """
    path = download_path(model_name, cache_dir)
    source = MODEL_REGISTRY[model_name]
    expected = source["sha256"]
    if path.exists():
        if _sha256sum(path) == expected:
            log.info("Using verified cached model %s at %s.", model_name, path)
            return path
        log.warning("Cached model %s failed SHA-256 verification.", path)

    path.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_HTTPSOnly)
    with staged_file_path(path) as staged:
        for url in dict.fromkeys(source["urls"]):
            log.info("Downloading %s from %s.", model_name, url)
            try:
                with (
                    opener.open(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
                    open(staged, "wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
            except (http.client.HTTPException, OSError, ValueError) as exc:
                log.warning("Download failed from %s: %s", url, exc)
                continue
            actual = _sha256sum(Path(staged))
            if actual == expected:
                break
            log.warning(
                "SHA-256 verification failed for %s. Expected %s, got %s.",
                url,
                expected,
                actual,
            )
        else:
            raise RuntimeError(
                f"Failed to download model {model_name!r} from all sources"
            )
    return path
