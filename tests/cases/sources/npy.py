# SPDX-License-Identifier: LGPL-3.0-or-later
"""NPY frame columns and small systems in source order."""

from pathlib import (
    Path,
)

import numpy as np


def write_system(
    root: Path,
    types: np.ndarray,
    sets: list[dict[str, np.ndarray]],
    *,
    type_map: list[str] | None = None,
) -> str:
    """Write fields in set order and return the system path for the data reader."""
    root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root / "type.raw", types, fmt="%d")
    if type_map is not None:
        (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    for index, fields in enumerate(sets):
        directory = root / f"set.{index:03d}"
        directory.mkdir(exist_ok=True)
        for key, values in fields.items():
            np.save(directory / f"{key}.npy", values)
    return str(root)


def _create_small_system(
    path: str, natoms_o: int = 2, natoms_h: int = 4, nframes: int = 10
) -> None:
    """Create a minimal deepmd data system with few atoms."""
    natoms = natoms_o + natoms_h
    rng = np.random.default_rng(42)
    box_len = 5.0
    box = np.zeros((nframes, 9), dtype=np.float32)
    box[:, 0] = box_len
    box[:, 4] = box_len
    box[:, 8] = box_len
    coord = rng.uniform(0, box_len, size=(nframes, natoms * 3)).astype(np.float32)
    energy = rng.normal(-100, 10, size=(nframes,)).astype(np.float32)
    force = rng.normal(0, 1, size=(nframes, natoms * 3)).astype(np.float32)
    virial = rng.normal(0, 1, size=(nframes, 9)).astype(np.float32)
    arrays = {
        "coord": coord,
        "force": force,
        "energy": energy,
        "box": box,
        "virial": virial,
    }
    types = np.repeat([0, 1], [natoms_o, natoms_h])
    write_system(Path(path), types, [arrays], type_map=["O", "H"])


def _generate_random_data_dir(
    path: str,
    atom_types: list[int],
    nframes: int,
    seed: int,
    nfparam: int = 0,
    naparam: int = 0,
) -> None:
    """Create a minimal deepmd data directory with random data."""
    rng = np.random.RandomState(seed)
    natoms = len(atom_types)
    # The cell is just wider than twice the 3 Å descriptor cutoff.
    box_length = 6.5
    fields = {
        "box": np.tile((np.eye(3) * box_length).flatten(), (nframes, 1)),
        "coord": rng.random((nframes, natoms * 3)) * box_length,
        "energy": rng.random(nframes),
        "force": rng.random((nframes, natoms * 3)),
    }
    if nfparam > 0:
        fields["fparam"] = rng.random((nframes, nfparam))
    if naparam > 0:
        fields["aparam"] = rng.random((nframes, natoms * naparam))
    write_system(Path(path), np.asarray(atom_types), [fields])


def energy_stat_sample() -> list[dict[str, np.ndarray | np.float32 | None]]:
    """Return NumPy statistics input for the minimal energy model.

    Returns
    -------
    list[dict[str, np.ndarray | np.float32 | None]]
        One sampled system containing energy labels for two atom types.
    """
    return [
        {
            "coord": np.array(
                [
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
                ],
                dtype=np.float64,
            ),
            "atype": np.array([[0, 0], [1, 1]], dtype=np.int64),
            "box": None,
            "natoms": np.array(
                [[2, 2, 2, 0], [2, 2, 0, 2]],
                dtype=np.int64,
            ),
            "energy": np.array([[2.0], [4.0]], dtype=np.float64),
            "find_energy": np.float32(1.0),
            "fparam": np.array([[1.0], [3.0]], dtype=np.float64),
            "find_fparam": np.float32(1.0),
            "aparam": np.array(
                [
                    [[1.0], [2.0]],
                    [[4.0], [7.0]],
                ],
                dtype=np.float64,
            ),
            "find_aparam": np.float32(1.0),
        }
    ]
