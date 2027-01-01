# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read supplied coordinates or generate a conformer from SMILES."""

from __future__ import (
    annotations,
)

import warnings
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
from dpdata.periodic_table import (
    ELEMENTS,
)


def read_mol_coords(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read elements and coordinates in angstrom from a V2000 MOL file."""
    mol_path = Path(path)
    lines = mol_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Bad MOL file (too short): {mol_path}")

    counts = lines[3]
    try:
        natoms = int(counts[0:3])
    except ValueError:
        parts = counts.split()
        if not parts:
            raise ValueError(f"Bad MOL counts line: {mol_path}") from None
        natoms = int(parts[0])

    atom_lines = lines[4 : 4 + natoms]
    if len(atom_lines) != natoms:
        raise ValueError(f"Bad MOL atom block length: {mol_path}")

    symbols: list[str] = []
    coords: list[list[float]] = []
    for atom_line in atom_lines:
        if len(atom_line) >= 34:
            x = float(atom_line[0:10])
            y = float(atom_line[10:20])
            z = float(atom_line[20:30])
            symbol = atom_line[31:34].strip()
        else:
            parts = atom_line.split()
            if len(parts) < 4:
                raise ValueError(f"Bad MOL atom line: {mol_path}")
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            symbol = parts[3]
        if symbol not in ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r} in {mol_path}")
        symbols.append(symbol)
        coords.append([x, y, z])

    return symbols, np.asarray(coords, dtype=np.float64)


def _read_xyz_coords(path: str | Path) -> tuple[list[str], np.ndarray]:
    xyz_path = Path(path)
    lines = xyz_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 2:
        raise ValueError(f"Bad XYZ file (too short): {xyz_path}")
    try:
        natoms = int(lines[0].strip())
    except ValueError:
        raise ValueError(f"Bad XYZ atom count line: {xyz_path}") from None
    atom_lines = lines[2 : 2 + natoms]
    if len(atom_lines) != natoms:
        raise ValueError(f"Bad XYZ atom block length: {xyz_path}")

    symbols: list[str] = []
    coords: list[list[float]] = []
    for atom_line in atom_lines:
        parts = atom_line.split()
        if len(parts) < 4:
            raise ValueError(f"Bad XYZ atom line: {xyz_path}")
        symbol = parts[0]
        if symbol not in ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r} in {xyz_path}")
        symbols.append(symbol)
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return symbols, np.asarray(coords, dtype=np.float64)


def _read_rdkit_coords(path: str | Path) -> tuple[list[str], np.ndarray]:
    structure_path = Path(path)
    try:
        from rdkit import (
            Chem,
        )
    except ImportError as exc:
        raise ImportError(
            "RDKit is required to read .sdf and .pdb files from mol_dir."
        ) from exc

    suffix = structure_path.suffix.lower()
    if suffix == ".sdf":
        supplier = Chem.SDMolSupplier(str(structure_path), removeHs=False)
        mol = next((m for m in supplier if m is not None), None)
    elif suffix == ".pdb":
        mol = Chem.MolFromPDBFile(str(structure_path), removeHs=False)
    else:
        raise ValueError(f"Unsupported structure file extension: {structure_path}")
    if mol is None:
        raise ValueError(f"Could not read structure file: {structure_path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Structure file has no 3D conformer: {structure_path}")

    return _conformer_coords(mol, str(structure_path))


def _conformer_coords(mol: Any, source: str) -> tuple[list[str], np.ndarray]:
    """Return elements and coordinates in the conformer's atom order."""
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    for symbol in symbols:
        if symbol not in ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r} in {source}")
    return symbols, np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)


def read_structure_coords(path: str | Path) -> tuple[list[str], np.ndarray]:
    structure_path = Path(path)
    suffix = structure_path.suffix.lower()
    if suffix == ".mol":
        return read_mol_coords(structure_path)
    if suffix == ".xyz":
        return _read_xyz_coords(structure_path)
    if suffix in {".sdf", ".pdb"}:
        return _read_rdkit_coords(structure_path)
    raise ValueError(
        f"Unsupported pre-generated structure file extension {suffix!r}; "
        "expected .mol, .sdf, .xyz, or .pdb"
    )


@dataclass(frozen=True)
class Conformer:
    """Generated coordinates in angstrom, molecular identity and relaxation result."""

    symbols: list[str]
    coordinates: np.ndarray
    smiles: str
    optimization: str


def _molecule(smiles: str) -> tuple[Any, str] | None:
    """Parse a molecule once for both grouping and coordinate generation."""
    try:
        from rdkit import (
            Chem,
        )
    except ImportError as exc:
        raise ImportError(
            "Install the rdkit extra to group or generate conformers by SMILES. "
            "For existing MOL or XYZ files, supply group IDs without a SMILES column."
        ) from exc
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    return mol, Chem.MolToSmiles(mol)


def generate_conformer(
    smiles: str,
    *,
    random_seed: int = 42,
) -> Conformer:
    """Generate a 3D conformer from a SMILES string via RDKit ETKDGv3."""
    molecule = _molecule(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    from rdkit import (
        Chem,
    )
    from rdkit.Chem import (
        AllChem,
    )

    mol, canonical = molecule
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    if hasattr(params, "maxAttempts"):
        params.maxAttempts = 1000
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.maxIterations = 2000
        params.ignoreSmoothingFailures = True
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        raise ValueError(f"RDKit failed to embed 3D coordinates for SMILES: {smiles!r}")
    try:
        use_mmff = AllChem.MMFFHasAllMoleculeParams(mol)
        if use_mmff:
            status = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
            use_mmff = status >= 0
    except (RuntimeError, ValueError):
        use_mmff = False
    if not use_mmff:
        try:
            status = AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        except (RuntimeError, ValueError):
            status = -1
    reason = "converged"
    if status:
        reason = "did not converge" if status > 0 else "was unavailable"
        warnings.warn(
            f"Using the generated conformer for {smiles!r}. Optimization {reason}.",
            RuntimeWarning,
            stacklevel=2,
        )

    symbols, coords = _conformer_coords(mol, f"SMILES {smiles!r}")
    method = "MMFF" if use_mmff else "UFF"
    return Conformer(symbols, coords, canonical, f"{method} {reason}")
