# SPDX-License-Identifier: LGPL-3.0-or-later
"""Recalculate the isolated-molecule Hessian example with PySCF."""

import argparse
import shutil
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)

import numpy as np
from pyscf import (
    gto,
    scf,
)
from pyscf.data.nist import (
    BOHR,
    HARTREE2EV,
)


def calculate(
    symbols: list[str], coord: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the RHF energy in eV, forces in eV/Å and Hessian in eV/Å²."""
    molecule = gto.M(
        atom=list(zip(symbols, coord.reshape(-1, 3).tolist(), strict=True)),
        unit="Angstrom",
        charge=0,
        spin=0,
        basis="sto-3g",
        symmetry=False,
        verbose=0,
        max_memory=1024,
    )
    model = scf.RHF(molecule)
    model.conv_tol = 1e-12
    model.conv_tol_grad = 1e-8
    model.conv_tol_cpscf = 1e-11
    model.max_cycle = 240
    energy = model.kernel()
    if not model.converged:
        raise RuntimeError(f"RHF did not converge after {model.cycles} cycles.")
    force = -model.nuc_grad_method().kernel() * (HARTREE2EV / BOHR)
    # PySCF returns H[i, j, a, b]. The Cartesian matrix uses H[3i+a, 3j+b].
    hessian = model.Hessian().kernel().transpose(0, 2, 1, 3) * (HARTREE2EV / BOHR**2)
    return energy * HARTREE2EV, force.ravel(), hessian.ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="An unused path inside an existing directory."
    )
    output = parser.parse_args().output
    if not output.parent.is_dir():
        parser.error(f"Expected an existing parent directory. Got {output.parent}.")
    if output.exists() or output.is_symlink():
        parser.error(f"Choose an unused output path. Found {output}.")
    source = Path(__file__).resolve().parents[2] / "datasets" / "hessian-rhf"
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "hessian-rhf"
        for name in ("H8C4N2O", "H10C5N2O"):
            system = source / name
            target = stage / name
            data = target / "set.000"
            data.mkdir(parents=True)
            for file in ("type.raw", "type_map.raw"):
                (target / file).write_text((system / file).read_text(), newline="\n")
            for file in ("coord.npy", "box.npy"):
                shutil.copyfile(system / "set.000" / file, data / file)
            elements = (target / "type_map.raw").read_text().split()
            types = np.loadtxt(target / "type.raw", dtype=int)
            symbols = [elements[t] for t in types]
            labels = [calculate(symbols, x) for x in np.load(data / "coord.npy")]
            for key, values in zip(
                ("energy", "force", "hessian"), zip(*labels, strict=True), strict=True
            ):
                np.save(data / f"{key}.npy", values)
        stage.rename(output)


if __name__ == "__main__":
    main()
