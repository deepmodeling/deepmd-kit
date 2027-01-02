# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare nonperiodic QM9 molecules for Uni-Mol masking."""

from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)

import lmdb
import msgpack
import numpy as np


def encode(array: np.ndarray) -> dict:
    """Retain the element type, byte order and shape of each frame field."""
    return {
        "type": array.dtype.str,
        "shape": list(array.shape),
        "data": array.tobytes(order="C"),
    }


def write_split(source: Path, destination: Path) -> None:
    """Write one mixed-type QM9 set with the atom order of each molecule."""
    names = (source / "type_map.raw").read_text().split()
    block = source / "set.000000"
    types = np.load(block / "real_atom_types.npy")
    xyz = np.load(block / "coord.npy")
    nframes, natoms = types.shape
    if not nframes or xyz.shape != (nframes, 3 * natoms):
        raise ValueError(f"Expected one coordinate row per molecule in {block}")
    if not (source / "nopbc").is_file() or not np.isfinite(xyz).all():
        raise ValueError(f"Expected finite nonperiodic coordinates in {source}")
    if types.dtype.kind not in "iu" or not ((0 <= types) & (types < len(names))).all():
        raise ValueError(
            f"Expected atom types in the range [0, {len(names)}) in {block}"
        )
    metadata = {
        "nframes": nframes,
        "type_map": names,
        "frame_nlocs": [natoms] * nframes,
    }
    with lmdb.open(str(destination)) as env, env.begin(write=True) as txn:
        for i in range(nframes):
            frame = {
                "atom_types": encode(types[i]),
                "coords": encode(xyz[i].reshape(natoms, 3)),
            }
            txn.put(f"{i:012d}".encode(), msgpack.packb(frame, use_bin_type=True))
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))


def main() -> None:
    root = Path("datasets/qm9")
    destination = root / "unimol"
    if destination.exists(follow_symlinks=False):
        raise FileExistsError(f"Choose a fresh example directory. Found {destination}.")
    with TemporaryDirectory(dir=root) as directory:
        staged = Path(directory)
        write_split(root / "bands/train/0", staged / "train.lmdb")
        write_split(root / "bands/validation", staged / "validation.lmdb")
        staged.rename(destination)


if __name__ == "__main__":
    main()
