# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the first periodic water frame from LAMMPS and DeepPot."""

import argparse
import sys
from pathlib import (
    Path,
)

import numpy as np

from deepmd.infer import (
    DeepPot,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="The .pt2 file supplied to pair_style.")
    parser.add_argument("tag", help="Read TAG.log and TAG.dump from the run.")
    args = parser.parse_args()

    system = Path("datasets/water/tiny")
    coord = np.load(system / "set.000/coord.npy")[:1].reshape(1, -1, 3)
    cell = np.load(system / "set.000/box.npy")[:1].astype(float).reshape(3, 3)
    types = np.loadtxt(system / "type.raw", dtype=int)
    elements = (system / "type_map.raw").read_text().split()
    np.testing.assert_equal(elements, ["O", "H"])

    # The water input uses an orthogonal box and one-based IDs in dataset order.
    dump = Path(f"{args.tag}.dump")
    with dump.open() as stream:
        header = [next(stream).strip() for _ in range(9)]
        atoms = np.loadtxt(stream)
    np.testing.assert_equal(header[1], "0")
    np.testing.assert_equal(header[4], "ITEM: BOX BOUNDS pp pp pp")
    np.testing.assert_equal(header[8], "ITEM: ATOMS id type x y z fx fy fz")
    bounds = np.loadtxt(header[5:8])
    np.testing.assert_allclose(np.diag(bounds[:, 1] - bounds[:, 0]), cell, rtol=1e-12)
    np.testing.assert_array_equal(atoms[:, 0], np.arange(1, types.size + 1))
    np.testing.assert_array_equal(atoms[:, 1], types + 1)
    np.testing.assert_allclose(atoms[:, 2:5], coord[0], atol=1e-12, rtol=0)

    columns = "Step Atoms PotEng Volume Pxx Pyy Pzz Pxy Pxz Pyz".split()
    with Path(f"{args.tag}.log").open() as log:
        for line in log:
            if line.split() == columns:
                step, count, pe, volume, *pressure = map(float, next(log).split())
                break
        else:
            raise ValueError(f"Missing step-zero water thermo table in {args.tag}.log")
    np.testing.assert_equal([step, count], [0, types.size])
    np.testing.assert_allclose(volume, np.linalg.det(cell), rtol=1e-12)

    with DeepPot(args.model) as model:
        np.testing.assert_equal(model.get_type_map(), elements)
        energy, forces, virial = model.eval(coord, cell.reshape(1, 9), types)

    # At zero velocity the pressure comes entirely from the pair virial.
    # LAMMPS reports six components in bar and the volume in cubic angstroms.
    pair_virial = np.array(pressure) * volume / 1.6021765e6
    # The pair style transposes the DeePMD virial into LAMMPS tensor order.
    expected_virial = virial[0, [0, 4, 8, 3, 6, 7]]
    for name, unit, actual, expected, atol in (
        ("energy", "eV", pe, energy.item(), 1e-4),
        ("force", "eV/Å", atoms[:, 5:], forces[0], 1e-5),
        ("virial", "eV", pair_virial, expected_virial, 1e-4),
    ):
        if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
            raise ValueError(f"Nonfinite {name} in LAMMPS or Python results")
        delta = np.abs(actual - expected)
        location = ""
        if name == "force":
            atom, axis = np.unravel_index(delta.argmax(), delta.shape)
            location = f" at atom ID {int(atoms[atom, 0])}, {'xyz'[axis]}"
        elif name == "virial":
            component = ("xx", "yy", "zz", "xy", "xz", "yz")[delta.argmax()]
            location = f" in {component}"
        sys.stdout.write(f"Largest {name} error{location}: {delta.max():.6g} {unit}\n")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)


if __name__ == "__main__":
    main()
