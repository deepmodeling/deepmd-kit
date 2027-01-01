# SPDX-License-Identifier: LGPL-3.0-or-later
"""Download named pretrained models and verify their cached weights."""

from __future__ import (
    annotations,
)

import hashlib
import http.client
import logging
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import (
    Path,
)

from deepmd.pretrained.registry import (
    MODEL_REGISTRY,
    available_model_names,
)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "deepmd" / "pretrained" / "models"
DOWNLOAD_TIMEOUT_SECONDS = 120


def _validate_download_url(url: str) -> None:
    """Validate that download URL uses HTTPS scheme."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Unsupported URL scheme for download: {parsed.scheme}")


def _sha256sum(path: Path) -> str:
    """Calculate SHA256 checksum of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_file(url: str, destination: Path) -> None:
    """Stream a mirror's response to a private staging file."""
    _validate_download_url(url)
    with (
        urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
        destination.open("wb") as out_file,
    ):
        shutil.copyfileobj(response, out_file)


def download_path(model_name: str, cache_dir: Path | None = None) -> Path:
    """Resolve a registered model's cache path without accessing the network."""
    model_info = MODEL_REGISTRY.get(model_name)
    if model_info is None:
        available = ", ".join(available_model_names())
        if not available:
            raise ValueError(
                "No built-in pretrained models are available. Supply a local model path."
            )
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")

    return (cache_dir or DEFAULT_CACHE_DIR) / model_info["filename"]


def download_model(
    model_name: str,
    *,
    cache_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Download one model from a verified source or reuse a valid cached file.

    Try mirrors in registration order. Publish the file atomically only
    after checking the complete response against its registered digest.
    """
    log = logger or logging.getLogger(__name__)

    output_path = download_path(model_name, cache_dir)
    model_info = MODEL_REGISTRY[model_name]
    expected_sha256 = model_info["sha256"]

    if output_path.exists():
        actual = _sha256sum(output_path)
        if actual == expected_sha256:
            log.info("Using verified cached model %s at %s.", model_name, output_path)
            return output_path
        log.warning(
            "Cached file for '%s' failed SHA256 check, re-downloading...",
            model_name,
        )

    urls = dict.fromkeys(model_info["urls"])
    if not urls:
        raise RuntimeError(f"No download URL configured for model '{model_name}'")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, url in enumerate(urls, start=1):
        log.info(
            "Downloading '%s' (source %d/%d): %s",
            model_name,
            idx,
            len(urls),
            url,
        )
        with tempfile.TemporaryDirectory(dir=output_path.parent) as stage:
            candidate = Path(stage) / output_path.name
            try:
                _download_file(url, candidate)
            except (http.client.HTTPException, OSError, ValueError) as exc:
                log.warning("Download attempt failed from %s: %s", url, exc)
                continue

            actual = _sha256sum(candidate)
            if actual != expected_sha256:
                log.warning(
                    "SHA256 verification failed for %s. Expected %s, got %s.",
                    url,
                    expected_sha256,
                    actual,
                )
                continue
            candidate.replace(output_path)

        log.info("Saved %s to %s.", model_name, output_path)
        return output_path

    raise RuntimeError(f"Failed to download model '{model_name}' from all sources")
