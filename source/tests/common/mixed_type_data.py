# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared NPY and LMDB writers for mixed-type statistics tests across backends."""

from pathlib import (
    Path,
)
from typing import (
    Any,
)

import lmdb
import msgpack
import numpy as np


def write_mixed_npy_system(
    root: Path,
    sets: list[dict[str, Any]],
    *,
    type_map: list[str] | None = None,
    type_raw: list[int] | None = None,
) -> Path:
    """Create a real mixed-type NumPy system directory on disk.

    Each entry in ``sets`` requires ``coord`` and ``real_atom_types`` and may
    optionally provide ``box``, ``energy``, and ``force``.
    """
    root.mkdir(parents=True, exist_ok=True)
    if type_map is not None:
        (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    first_types = np.asarray(sets[0]["real_atom_types"])
    natoms = first_types.shape[1]
    if type_raw is None:
        type_raw = [0] * natoms
    (root / "type.raw").write_text("\n".join(str(t) for t in type_raw) + "\n")
    for idx, spec in enumerate(sets):
        set_dir = root / f"set.{idx:03d}"
        set_dir.mkdir(parents=True, exist_ok=True)
        real_types = np.asarray(spec["real_atom_types"])
        nframes = real_types.shape[0]
        coords = np.asarray(spec["coord"], dtype=np.float64).reshape(nframes, -1)
        boxes = np.asarray(
            spec.get("box", np.tile((np.eye(3) * 10.0).reshape(-1), (nframes, 1))),
            dtype=np.float64,
        ).reshape(nframes, 9)
        np.save(set_dir / "coord.npy", coords)
        np.save(set_dir / "box.npy", boxes)
        np.save(set_dir / "real_atom_types.npy", real_types)
        if spec.get("energy") is not None:
            np.save(
                set_dir / "energy.npy",
                np.asarray(spec["energy"], dtype=np.float64).reshape(nframes, 1),
            )
        if spec.get("force") is not None:
            np.save(
                set_dir / "force.npy",
                np.asarray(spec["force"], dtype=np.float64).reshape(
                    nframes, natoms * 3
                ),
            )
    return root


def create_mixed_type_lmdb(
    path: Path,
    frames: list[dict[str, Any]],
    *,
    type_map: list[str],
) -> Path:
    """Create a real LMDB dataset on disk with per-frame types and labels.

    Each entry in ``frames`` requires ``atom_types`` and ``coord`` and may
    optionally provide ``box``, ``energy``, and ``force``.
    """
    env = lmdb.open(str(path), map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        meta = {
            "nframes": len(frames),
            "frame_idx_fmt": "012d",
            "type_map": list(type_map),
            "frame_nlocs": [len(frame["atom_types"]) for frame in frames],
            "system_info": {
                "natoms": [len(frames[0]["atom_types"])] + [0] * (len(type_map) - 1),
                "formula": "test",
            },
        }
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
        for idx, spec in enumerate(frames):
            atype = np.asarray(spec["atom_types"], dtype=np.int64)
            coord = np.asarray(spec["coord"], dtype=np.float64).reshape(-1, 3)
            box = np.asarray(
                spec.get("box", np.eye(3) * 10.0), dtype=np.float64
            ).reshape(3, 3)
            record = {
                "atom_types": {
                    "type": "<i8",
                    "shape": atype.shape,
                    "data": atype.tobytes(),
                },
                "coords": {
                    "type": "<f8",
                    "shape": coord.shape,
                    "data": coord.tobytes(),
                },
                "cells": {
                    "type": "<f8",
                    "shape": box.shape,
                    "data": box.tobytes(),
                },
            }
            if spec.get("energy") is not None:
                ener = np.asarray([spec["energy"]], dtype=np.float64)
                record["energies"] = {
                    "type": "<f8",
                    "shape": ener.shape,
                    "data": ener.tobytes(),
                }
            if spec.get("force") is not None:
                force = np.asarray(spec["force"], dtype=np.float64).reshape(-1, 3)
                record["forces"] = {
                    "type": "<f8",
                    "shape": force.shape,
                    "data": force.tobytes(),
                }
            txn.put(
                format(idx, "012d").encode(),
                msgpack.packb(record, use_bin_type=True),
            )
    env.close()
    return path
