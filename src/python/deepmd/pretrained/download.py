# SPDX-License-Identifier: LGPL-3.0-or-later
"""Download named pretrained models and verify their cached weights."""

from __future__ import (
    annotations,
)

import concurrent.futures
import hashlib
import logging
import shutil
import tempfile
import time
import urllib.error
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
SOURCE_PROBE_TIMEOUT_SECONDS = 8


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


def _probe_download_url(url: str) -> float | None:
    """Probe one URL and return latency seconds if reachable; else None."""
    _validate_download_url(url)
    request = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-0"},
        method="GET",
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=SOURCE_PROBE_TIMEOUT_SECONDS):
            pass
    except (urllib.error.URLError, OSError, ValueError):
        return None

    return time.monotonic() - start


def _rank_download_urls(urls: list[str]) -> list[str]:
    """Rank distinct sources by latency, keeping unreachable mirrors last."""
    urls = list(dict.fromkeys(urls))
    if len(urls) <= 1:
        return urls

    results: dict[str, float] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(urls))) as exe:
        future_to_url = {exe.submit(_probe_download_url, url): url for url in urls}
        for future in concurrent.futures.as_completed(future_to_url):
            url = future_to_url[future]
            latency = future.result()
            if latency is not None:
                results[url] = latency

    ranked_ok = sorted(results, key=lambda url: results[url])
    ranked_fail = [url for url in urls if url not in results]
    return ranked_ok + ranked_fail


def _download_file(url: str, destination: Path) -> None:
    """Stream a mirror's response to a private staging file."""
    _validate_download_url(url)
    with (
        urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
        destination.open("wb") as out_file,
    ):
        shutil.copyfileobj(response, out_file)


def download_model(
    model_name: str,
    *,
    cache_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Download one model from a verified source or reuse a valid cached file.

    Try mirrors in order of response time. Publish the file atomically only
    after checking the complete response against its registered digest.
    """
    log = logger or logging.getLogger(__name__)

    model_info = MODEL_REGISTRY.get(model_name)
    if model_info is None:
        available = ", ".join(available_model_names())
        if not available:
            raise ValueError(
                "No built-in pretrained models are available. Supply a local model path."
            )
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")

    output_path = (cache_dir or DEFAULT_CACHE_DIR) / model_info["filename"]
    expected_sha256 = model_info["sha256"]

    if output_path.exists():
        actual = _sha256sum(output_path)
        if actual == expected_sha256:
            log.info("Model '%s' already exists at: %s", model_name, output_path)
            return output_path
        log.warning(
            "Cached file for '%s' failed SHA256 check, re-downloading...",
            model_name,
        )

    urls = model_info["urls"]
    if not urls:
        raise RuntimeError(f"No download URL configured for model '{model_name}'")

    ranked_urls = _rank_download_urls(urls)
    if len(ranked_urls) > 1:
        log.info(
            "Selecting fastest source among %d candidates...",
            len(ranked_urls),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, url in enumerate(ranked_urls, start=1):
        log.info(
            "Downloading '%s' (source %d/%d): %s",
            model_name,
            idx,
            len(ranked_urls),
            url,
        )
        with tempfile.TemporaryDirectory(dir=output_path.parent) as stage:
            candidate = Path(stage) / output_path.name
            try:
                _download_file(url, candidate)
            except (urllib.error.URLError, OSError, ValueError) as exc:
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

        log.info("Downloaded '%s' to: %s", model_name, output_path)
        return output_path

    raise RuntimeError(f"Failed to download model '{model_name}' from all sources")
