# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterable,
)
from pathlib import (
    Path,
)

import numpy as np

from ..data.lmdb import (
    write_lmdb,
)


def _encode_array(arr: np.ndarray) -> dict:
    return {
        "nd": None,
        "type": str(arr.dtype),
        "kind": "",
        "shape": list(arr.shape),
        "data": arr.tobytes(),
    }


def _make_frame(natoms: int, seed: int, *, include_spin: bool = False) -> dict:
    """Synthetic LMDB frame matching the on-disk schema used by LmdbDataReader."""
    rng = np.random.RandomState(seed)
    half = natoms // 2
    frame = {
        "atom_numbs": [half, natoms - half],
        "atom_names": ["O", "H"],
        "atom_types": _encode_array(
            np.array([0] * half + [1] * (natoms - half), dtype=np.int64)
        ),
        "orig": _encode_array(np.zeros(3, dtype=np.float64)),
        "cells": _encode_array((np.eye(3) * 10.0).astype(np.float64)),
        "coords": _encode_array((rng.rand(natoms, 3) * 10.0).astype(np.float64)),
        "energies": _encode_array(np.array(rng.randn(), dtype=np.float64)),
        "forces": _encode_array(rng.randn(natoms, 3).astype(np.float64)),
    }
    if include_spin:
        spin = rng.randn(natoms, 3).astype(np.float64)
        spin[half:] = 0.0
        force_mag = rng.randn(natoms, 3).astype(np.float64)
        force_mag[half:] = 0.0
        frame["spin"] = _encode_array(spin)
        frame["force_mag"] = _encode_array(force_mag)
    return frame


def _create_test_lmdb(path: str, nframes: int, natoms: int) -> None:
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
    write_lmdb(path, metadata, (_make_frame(natoms, i) for i in range(nframes)))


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
