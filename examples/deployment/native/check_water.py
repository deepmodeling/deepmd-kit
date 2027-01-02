# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare SDK clients with a single-molecule checkpoint prediction."""

import argparse
import subprocess
from pathlib import (
    Path,
)

import numpy as np

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)


def _values(text: str) -> np.ndarray:
    """Read 19 values in energy, force and virial order."""
    rows = text.splitlines()
    if len(rows) == 1:
        return np.array(rows[0].split(), dtype=float).reshape(19)
    labels = [("energy", "(eV)")]
    labels.extend((f"force[{i}]", "(eV/angstrom)") for i in range(3))
    labels.extend((f"virial[{i}]", "(eV)") for i in range(3))
    values = []
    for line, label in zip(rows, labels, strict=True):
        key, unit, *numbers = line.split()
        np.testing.assert_equal((key, unit), label)
        np.testing.assert_equal(len(numbers), 1 if key == "energy" else 3)
        values.extend(numbers)
    return np.array(values, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clients", nargs="+", type=Path, help="Built SDK executables.")
    args = parser.parse_args()
    frames = AtomicFrames(
        positions=np.array([[[5.9572, 5, 5], [5, 5, 5], [4.76, 5.927, 5]]]),
        atom_types=np.array([1, 0, 1]),
        type_map=("O", "H"),
        pbc=True,
        cell=10 * np.eye(3)[None],
    )
    tolerances = {"energy": 1e-4, "force": 1e-5, "virial": 1e-4}
    with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
        reference = session.predict(frames, outputs=tuple(tolerances))

    for client in args.clients:
        text = subprocess.check_output([client, "model.pt2"], text=True)
        energy, force, virial = np.split(_values(text), (1, 10))
        for name, actual in zip(tolerances, (energy, force, virial), strict=True):
            np.testing.assert_array_equal(reference.valid(name), True)
            expected = reference[name].reshape(-1)
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=tolerances[name], equal_nan=False
            )
            unit = "eV/Å" if name == "force" else "eV"
            print(client, name, np.max(np.abs(actual - expected)), unit)


if __name__ == "__main__":
    main()
