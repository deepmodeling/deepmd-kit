# SPDX-License-Identifier: LGPL-3.0-or-later
"""Synthetic atomistic frames and their LMDB storage format."""

from collections.abc import (
    Iterable,
    Iterator,
)
from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np


def write_lmdb(path: str | Path, metadata: dict, frames: Iterable[dict]) -> str:
    """Store the declared frames under keys formatted according to the metadata."""
    with (
        lmdb.open(str(path), map_size=50 * 1024 * 1024) as env,
        env.begin(write=True) as txn,
    ):
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index, frame in zip(range(metadata["nframes"]), frames, strict=True):
            key = format(index, metadata["frame_idx_fmt"]).encode()
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
    return str(path)


def _array(values: np.ndarray, *, named_type: bool = False) -> dict:
    return {
        "type": str(values.dtype) if named_type else values.dtype.str,
        "shape": values.shape,
        "data": values.tobytes(),
    }


def _type_counts(natoms: int) -> list[int]:
    oxygen = max(1, natoms // 3)
    return [oxygen, natoms - oxygen]


def _make_frame(natoms: int = 6, seed: int = 0) -> dict:
    """Create one binary system with roughly one oxygen for two hydrogens."""
    rng = np.random.RandomState(seed)
    counts = _type_counts(natoms)
    return {
        "atom_names": ["O", "H"],
        "atom_numbs": [_array(np.array([n], dtype=np.int64)) for n in counts],
        "atom_types": _array(np.repeat(np.arange(2, dtype=np.int64), counts)),
        "coords": _array(rng.randn(natoms, 3)),
        "cells": _array(np.eye(3) * 10.0),
        "energies": _array(rng.randn(1)),
        "forces": _array(rng.randn(natoms, 3)),
    }


def _create_lmdb(path: str, nframes: int = 10, natoms: int = 6) -> str:
    """Create a database with a uniform atom count and no frame index."""
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": "012d",
        "system_info": {"natoms": _type_counts(natoms), "formula": "test"},
    }
    return write_lmdb(path, metadata, (_make_frame(natoms, i) for i in range(nframes)))


def _create_mixed_nloc_lmdb(path: str) -> str:
    """Vary atom counts without an explicit frame index in the metadata."""
    sizes = [6] * 4 + [9] * 4 + [12] * 2
    metadata = {
        "nframes": len(sizes),
        "frame_idx_fmt": "012d",
        "system_info": {"natoms": _type_counts(sizes[0]), "formula": "mixed"},
    }
    return write_lmdb(path, metadata, (_make_frame(n, i) for i, n in enumerate(sizes)))


def _create_lmdb_with_system_ids(
    path: str,
    system_frames: list[int],
    natoms: int | list[int] = 6,
    type_map: list[str] | None = None,
) -> str:
    """Index frames by system and by the atom count of each system."""
    counts = [natoms] * len(system_frames) if isinstance(natoms, int) else natoms
    ids = np.repeat(np.arange(len(system_frames)), system_frames).tolist()
    sizes = [counts[i] for i in ids]
    metadata = {
        "nframes": len(ids),
        "frame_idx_fmt": "012d",
        "system_info": {"natoms": _type_counts(counts[0])},
        "frame_system_ids": ids,
        "frame_nlocs": sizes,
    }
    if type_map is not None:
        metadata["type_map"] = type_map
    frames = (_make_frame(n, i % 100) for i, n in enumerate(sizes))
    return write_lmdb(path, metadata, frames)


def _create_lmdb_with_extra_keys(
    path: str, nframes: int = 5, natoms: int = 6, extra_keys: dict | None = None
) -> str:
    """Supply extra labels as a mapping from name to (shape function, dtype)."""
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": "012d",
        "type_map": ["O", "H"],
        "system_info": {"natoms": _type_counts(natoms)},
    }

    def frames() -> Iterator[dict]:
        rng = np.random.RandomState(0)
        for index in range(nframes):
            frame = _make_frame(natoms, index)
            for name, (shape, dtype) in (extra_keys or {}).items():
                values = rng.rand(*shape(natoms)).astype(dtype)
                frame[name] = _array(values, named_type=True)
            yield frame

    return write_lmdb(path, metadata, frames())
