# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cache one system's pooled descriptors by model, geometry and conditions."""

from __future__ import (
    annotations,
)

import hashlib
import json
import os
from pathlib import (
    Path,
)
from tempfile import (
    NamedTemporaryFile,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from dpa_adapt.data.loader import (
    _condition_batches,
)

if TYPE_CHECKING:
    import dpdata


# Version of the cached descriptor contract. Increment when descriptor
# evaluation or pooling semantics change feature values for an unchanged
# checkpoint file and system inputs.
CACHE_VERSION = 2


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", os.path.join(str(Path.home()), ".cache"))
    return Path(base) / "dpa_adapt" / "desc_cache"


def _hash_array(h: hashlib._Hash, arr: np.ndarray) -> None:
    """Fold an array's shape, dtype, and full byte content into *h*.

    The contiguous buffer is fed to :meth:`hashlib._Hash.update` directly via
    the buffer protocol, so no large intermediate ``bytes`` copy is made.
    """
    arr = np.ascontiguousarray(arr)
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr)


def _system_fingerprint(system: dpdata.System) -> str:
    """Hash geometry, species and the frame ranges of supplied conditions.

    A cache hit must be identifiable without loading the model. Include all
    potential condition columns, even when a particular head ignores one.
    """
    d = system.data

    h = hashlib.sha1()
    _hash_array(h, np.asarray(d.get("real_atom_types", d["atom_types"])))
    names = d.get("real_atom_names", d.get("atom_names", []))
    h.update(json.dumps(list(map(str, names))).encode())
    h.update(str(bool(d.get("nopbc", False))).encode())
    _hash_array(h, np.asarray(d["coords"]))
    if "cells" in d:
        _hash_array(h, np.asarray(d["cells"]))
    for frames, conditions in _condition_batches(system):
        for key, values in sorted(conditions.items()):
            h.update(f"{key}:{frames.start}:{frames.stop}".encode())
            _hash_array(h, values)
    return h.hexdigest()[:16]


def checkpoint_revision(pretrained: str) -> tuple[str, tuple[int, ...]]:
    """Identify the resolved checkpoint without rereading its weights.

    Numbered files and their aliases resolve to the same file. The inode and
    change time distinguish a replacement even when size and mtime are preserved.
    """
    path = Path(pretrained).resolve()
    stat = path.stat()
    revision = (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    return str(path), revision


def descriptor_key(
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    type_map: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Identify one checkpoint revision and feature transform without loading weights."""
    return json.dumps(
        (
            CACHE_VERSION,
            *checkpoint_revision(pretrained),
            model_branch,
            "descriptor",
            pooling,
            type_map or (),
        )
    )


def descriptor_path(system: dpdata.System, key: str) -> Path:
    """Return the cache path for one system under a descriptor identity."""
    payload = f"{CACHE_VERSION}|{_system_fingerprint(system)}|{key}"
    fp = hashlib.sha1(payload.encode()).hexdigest()[:16]
    return _cache_dir() / f"v{CACHE_VERSION}" / "per_system" / f"{fp}.npy"


def save_descriptors(path: Path, features: np.ndarray) -> None:
    """Publish a complete array so concurrent readers never see partial writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(stream.name)
    try:
        with stream:
            np.save(stream, features)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
