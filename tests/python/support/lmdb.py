# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB records shared by decoding and sampling tests."""

from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np

from ...cases.data.lmdb import (
    _create_lmdb,
    _create_mixed_nloc_lmdb,
    water_frame,
)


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
