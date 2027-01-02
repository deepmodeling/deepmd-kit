# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spin pair setup shared by the Python host and MPI drivers."""

import ctypes
from pathlib import (
    Path,
)

from lammps import lammps as Lammps


def spin_commands(
    data_file: Path, model: Path, pair_style: str, options: str = ""
) -> list[str]:
    """Set up the NiO system with an atom map for ghost ownership."""
    return [
        "units metal",
        "boundary p p p",
        "atom_style spin",
        "atom_modify map yes",
        "neighbor 2.0 bin",
        "neigh_modify every 10 delay 0 check no",
        f"read_data {data_file.resolve()}",
        "mass 1 58",
        "mass 2 16",
        "timestep 0.0005",
        "fix 1 all nve",
        f"pair_style {pair_style} {model.resolve()} {options}".rstrip(),
        "pair_coeff * *",
        "compute fmprop all property/atom fmx fmy fmz",
    ]


def set_pair_scale(lmp: Lammps, factor: float) -> None:
    """Set the pair scale matrix entry through the LAMMPS C API."""
    # Python extract_pair reads a scalar. Pair::extract exposes a double**.
    extract = lmp.lib.lammps_extract_pair
    previous = extract.restype
    extract.restype = ctypes.POINTER(ctypes.POINTER(ctypes.c_double))
    try:
        scale = extract(lmp.lmp, b"scale")
    finally:
        extract.restype = previous
    assert scale, "Pair::extract('scale') returned null"
    scale[1][1] = factor
