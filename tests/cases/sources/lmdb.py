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


def training_array(values: np.ndarray) -> dict:
    """Encode the NumPy metadata carried by training datasets."""
    return {"nd": None, "kind": "", **_array(values, named_type=True)}


def _type_counts(natoms: int) -> list[int]:
    oxygen = max(1, natoms // 3)
    return [oxygen, natoms - oxygen]


def water_frame(natoms: int = 6, seed: int = 0) -> dict:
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
    return write_lmdb(path, metadata, (water_frame(natoms, i) for i in range(nframes)))


def _create_mixed_nloc_lmdb(path: str, *, seed_offset: int = 0) -> str:
    """Vary atom counts without an explicit frame index in the metadata."""
    sizes = [6] * 4 + [9] * 4 + [12] * 2
    metadata = {
        "nframes": len(sizes),
        "frame_idx_fmt": "012d",
        "system_info": {"natoms": _type_counts(sizes[0]), "formula": "mixed"},
    }
    frames = (water_frame(n, i) for i, n in enumerate(sizes, start=seed_offset))
    return write_lmdb(path, metadata, frames)


def _create_lmdb_with_system_ids(
    path: str,
    system_frames: list[int],
    natoms: int | list[int] = 6,
    type_map: list[str] | None = None,
    *,
    seed_offset: int = 0,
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
    frames = (water_frame(n, i) for i, n in enumerate(sizes, start=seed_offset))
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
            frame = water_frame(natoms, index)
            for name, (shape, dtype) in (extra_keys or {}).items():
                values = rng.rand(*shape(natoms)).astype(dtype)
                frame[name] = _array(values, named_type=True)
            yield frame

    return write_lmdb(path, metadata, frames())


def training_frame(natoms: int, seed: int, *, include_spin: bool = False) -> dict:
    """Synthetic LMDB frame matching the on-disk schema used by LmdbDataReader."""
    rng = np.random.RandomState(seed)
    half = natoms // 2
    frame = {
        "atom_numbs": [half, natoms - half],
        "atom_names": ["O", "H"],
        "atom_types": training_array(
            np.array([0] * half + [1] * (natoms - half), dtype=np.int64)
        ),
        "orig": training_array(np.zeros(3, dtype=np.float64)),
        "cells": training_array((np.eye(3) * 10.0).astype(np.float64)),
        "coords": training_array((rng.rand(natoms, 3) * 10.0).astype(np.float64)),
        "energies": training_array(np.array(rng.randn(), dtype=np.float64)),
        "forces": training_array(rng.randn(natoms, 3).astype(np.float64)),
    }
    if include_spin:
        spin = rng.randn(natoms, 3).astype(np.float64)
        spin[half:] = 0.0
        force_mag = rng.randn(natoms, 3).astype(np.float64)
        force_mag[half:] = 0.0
        frame["spin"] = training_array(spin)
        frame["force_mag"] = training_array(force_mag)
    return frame


def write_training_lmdb(path: str, nframes: int, natoms: int) -> None:
    """Write a minimal LMDB containing *nframes* frames of *natoms* atoms each."""
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": "012d",
        "system_info": {
            "formula": f"O{natoms // 2}H{natoms - natoms // 2}",
            "natoms": [natoms // 2, natoms - natoms // 2],
            "nframes": nframes,
        },
    }
    write_lmdb(path, metadata, (training_frame(natoms, i) for i in range(nframes)))


def write_mixed_lmdb(
    path: str | Path, frame_nlocs: list[int], frames: Iterable[dict]
) -> None:
    """Index heterogeneous frames using the first training system's type counts."""
    half = frame_nlocs[0] // 2
    metadata = {
        "nframes": len(frame_nlocs),
        "frame_idx_fmt": "012d",
        "frame_nlocs": frame_nlocs,
        "type_map": ["O", "H"],
        "system_info": {
            "formula": "mixed",
            "natoms": [half, frame_nlocs[0] - half],
            "nframes": len(frame_nlocs),
        },
    }
    write_lmdb(path, metadata, frames)


def incomplete_atomic_labels(tmp_path: Path) -> str:
    """Only the first frame has an atomic label. Both have total energies."""
    path = _create_lmdb(str(tmp_path / "atomic.lmdb"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in range(2):
            frame = water_frame(2, seed=index)
            frame["energies"]["data"] = np.array([2.0 + 2 * index]).tobytes()
            if index == 0:
                frame["atomic_energy"] = {
                    "type": "<f8",
                    "data": np.array([10.0, 20.0]).tobytes(),
                }
            else:
                frame["find_atomic_energy"] = 0.0
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))
    return path


def phantom_hessians(tmp_path: Path) -> str:
    """Alternate compact and full Hessians with one inactive slot per frame."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i in range(10):
            key = format(i, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            types = frame["atom_types"]
            atype = np.frombuffer(types["data"], dtype=types["type"]).copy()
            atype[1] = -1
            types["data"] = atype.tobytes()
            d = 3 * (len(atype) - 1)
            h = np.arange(d * d, dtype=np.float32).reshape(d, d)
            # The matrix may include the stored phantom on both axes.
            if i % 2:
                keep = np.repeat(atype >= 0, 3)
                full = np.full((d + 3, d + 3), np.nan, dtype=np.float32)
                full[np.ix_(keep, keep)] = h
                h = full
            rows = np.arange(len(atype), dtype=np.float32)
            for field, values in (
                ("hessian", h),
                ("auxiliary", np.repeat(rows, 3)),
                ("atomic_energy", rows),
                ("atom_pref", rows),
            ):
                frame[field] = {"type": "<f4", "data": values.tobytes()}
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
    return path
