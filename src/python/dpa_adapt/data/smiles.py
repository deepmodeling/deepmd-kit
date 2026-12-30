# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert molecular structures or SMILES strings and scalar labels to DeePMD systems."""

from __future__ import (
    annotations,
)

import csv
import random
import re
import shutil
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


def _find_column(columns: list[str], choices: list[str]) -> str:
    lower_map = {col.lower(): col for col in columns}
    for choice in choices:
        if choice.lower() in lower_map:
            return lower_map[choice.lower()]
    raise KeyError(f"None of columns {choices} found in {columns}")


def _parse_property_value(raw_value: object) -> float:
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    text = str(raw_value).strip()
    try:
        return float(text)
    except ValueError:
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        if match:
            return float(match.group(0))
        raise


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

    return symbols, np.asarray(coords, dtype=np.float32)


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
    return symbols, np.asarray(coords, dtype=np.float32)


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

    conf = mol.GetConformer()
    symbols: list[str] = []
    coords: list[list[float]] = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r} in {structure_path}")
        pos = conf.GetAtomPosition(atom.GetIdx())
        symbols.append(symbol)
        coords.append([pos.x, pos.y, pos.z])
    return symbols, np.asarray(coords, dtype=np.float32)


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


def smiles_to_3d_coords(
    smiles: str,
    *,
    random_seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Generate a 3D conformer from a SMILES string via RDKit ETKDGv3."""
    try:
        from rdkit import (
            Chem,
        )
        from rdkit.Chem import (
            AllChem,
        )
    except ImportError as exc:
        raise ImportError(
            "RDKit is required to generate 3D coordinates from SMILES. "
            "Install rdkit, or provide mol_dir with pre-generated MOL files."
        ) from exc

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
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
        status = AllChem.EmbedMolecule(
            mol,
            randomSeed=int(random_seed),
            useRandomCoords=True,
            maxAttempts=2000,
            ignoreSmoothingFailures=True,
            enforceChirality=False,
        )
    if status != 0:
        raise ValueError(f"RDKit failed to embed 3D coordinates for SMILES: {smiles!r}")
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    except (RuntimeError, ValueError):
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        except (RuntimeError, ValueError) as exc:
            warnings.warn(
                f"Using the unoptimized conformer for {smiles!r}: {exc}",
                RuntimeWarning,
            )

    conf = mol.GetConformer()
    symbols: list[str] = []
    coords: list[list[float]] = []
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        symbol = atom.GetSymbol()
        if symbol not in ELEMENTS:
            raise ValueError(
                f"Unknown element {symbol!r} generated from SMILES {smiles!r}"
            )
        symbols.append(symbol)
        coords.append([pos.x, pos.y, pos.z])
    return symbols, np.asarray(coords, dtype=np.float32)


def _has_overlapping_atoms(coords: np.ndarray, tol: float) -> bool:
    if coords.shape[0] < 2:
        return False
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    return float(np.min(dist2)) < tol * tol


def _build_type_map_from_elements(used_elements: set[str]) -> list[str]:
    return [el for el in ELEMENTS if el in used_elements]


_Record = tuple[list[str], np.ndarray, float, int]  # symbols, coords, value, row_idx


def _table_rows(dataset: str | Path) -> list[dict[str, Any]]:
    """Read the table using the sheet or encoding used for format detection."""
    if Path(dataset).suffix.lower() in {".xlsx", ".xls"}:
        import pandas as pd

        return pd.read_excel(dataset, engine="openpyxl").to_dict(orient="records")
    with Path(dataset).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _records_from_table(
    dataset: str | Path,
    property_col: str,
    *,
    mol_dir: str | Path | None = None,
    mol_template: str = "id{row}.mol",
    smiles_col: str = "SMILES",
    overlap_tol: float = 1e-6,
    conformer_seed: int = 42,
) -> tuple[list[_Record], list[tuple[int, str, str]], int, int, list[dict[str, Any]]]:
    """Filter rows while preserving the input row index for both coordinate sources."""
    rows = _table_rows(dataset)
    if not rows:
        raise ValueError(f"No rows found in dataset: {dataset}")
    columns = list(rows[0])
    prop_col = _find_column(columns, [property_col, "Property"])
    if mol_dir is None:
        smiles_col = _find_column(columns, [smiles_col, "SMILES", "smi", "mol"])

    records: list[_Record] = []
    failed_rows: list[tuple[int, str, str]] = []
    skipped_zero = 0
    skipped_overlap = 0
    kept_rows = []
    for index, row in enumerate(rows):
        source = (
            str(row[smiles_col])
            if mol_dir is None
            else str((Path(mol_dir) / mol_template.format(row=index)).resolve())
        )
        try:
            if mol_dir is None:
                symbols, coords = smiles_to_3d_coords(
                    source, random_seed=conformer_seed + index
                )
            else:
                symbols, coords = read_structure_coords(source)
            value = _parse_property_value(row[prop_col])
            if not np.isfinite(value):
                raise ValueError(f"Expected a finite {prop_col}, got {value}.")
        except (OSError, RuntimeError, ValueError) as exc:
            failed_rows.append((index, source, str(exc)))
            continue
        if np.allclose(coords, 0.0):
            skipped_zero += 1
        elif _has_overlapping_atoms(coords, overlap_tol):
            skipped_overlap += 1
        else:
            records.append((symbols, coords, value, index))
            kept_rows.append(row)
    return records, failed_rows, skipped_zero, skipped_overlap, kept_rows


@dataclass
class SmilesDataResult:
    output_dir: Path
    train_systems: list[str]
    valid_systems: list[str]
    type_map: list[str]
    failed_rows: list[tuple[int, str, str]]
    samples_used: int
    skipped_zero: int
    skipped_overlap: int


def smiles_to_npy(
    data: dict[str, Any] | str | Path,
    *,
    output_dir: str | Path,
    property_name: str = "Property",
    property_col: str = "Property",
    train_ratio: float = 0.9,
    type_map: list[str] | None = None,
    mol_dir: str | Path | None = None,
    mol_template: str = "id{row}.mol",
    smiles_col: str = "SMILES",
    overlap_tol: float = 1e-6,
    split_seed: int | None = None,
    conformer_seed: int | None = None,
    overwrite: bool = False,
) -> SmilesDataResult:
    """Convert a CSV of molecules (SMILES or pre-generated structures) into ``deepmd/npy``.

    Parameters
    ----------
    data
        Path to a CSV file, or a dict with ``"dataset"`` key.
    output_dir
        Root directory for ``train/`` and ``valid/`` subdirectories.
    property_name
        Name of the property label (stored as ``set.*/{property_name}.npy``).
    property_col
        CSV column containing the target value.
    train_ratio
        Fraction of samples used for training (remainder = validation).
    type_map
        Element order for the output systems. Defaults to periodic table order.
    mol_dir
        Directory containing pre-generated structure files.  When omitted,
        SMILES are converted to 3D via RDKit.
    mol_template
        Template for structure filenames, e.g. ``"id{row}.mol"``. Supported
        extensions are ``.mol``, ``.sdf``, ``.xyz``, and ``.pdb``.
    smiles_col
        CSV column containing SMILES strings.
    overlap_tol
        Minimum inter-atomic distance (Å) below which a structure is rejected.
    split_seed : int, optional
        Random seed for train/valid splitting. Defaults to 42.
    conformer_seed : int, optional
        Random seed for RDKit 3D conformer generation. Defaults to 42.
    overwrite
        If True, remove *output_dir* before writing.

    Returns
    -------
    SmilesDataResult
    """
    import dpdata
    from dpdata.data_type import (
        Axis,
        DataType,
    )

    if split_seed is None:
        split_seed = 42
    if conformer_seed is None:
        conformer_seed = 42

    if isinstance(data, (str, Path)) or (isinstance(data, dict) and "dataset" in data):
        dataset = Path(data if isinstance(data, (str, Path)) else data["dataset"])
        mol_dir_value = (
            mol_dir
            if mol_dir is not None
            else data.get("mol_dir")
            if isinstance(data, dict)
            else None
        )
        smiles_col_value = (
            data.get("smiles_col", smiles_col) if isinstance(data, dict) else smiles_col
        )
        records, failed_rows, skipped_zero, skipped_overlap, _ = _records_from_table(
            dataset,
            property_col,
            mol_dir=mol_dir_value,
            mol_template=mol_template,
            smiles_col=smiles_col_value,
            overlap_tol=overlap_tol,
            conformer_seed=conformer_seed,
        )
    else:
        records, _ = records_from_direct_data(data)
        failed_rows, skipped_zero, skipped_overlap = [], 0, 0

    for row_idx, source, error in failed_rows:
        warnings.warn(
            f"Skipping row {row_idx}: {source!r} — {error}",
            RuntimeWarning,
        )

    used_elements = {symbol for symbols, _, _, _ in records for symbol in symbols}
    if type_map is None:
        type_map = _build_type_map_from_elements(used_elements)
    missing = used_elements.difference(type_map)
    if missing:
        raise ValueError(f"Elements absent from the type map: {sorted(missing)}.")
    if not type_map:
        raise RuntimeError("No usable elements found after filtering.")
    type_index = {el: i for i, el in enumerate(type_map)}

    # Only the measured property is supervised. Synthetic energies and
    # forces would silently turn missing labels into training targets.
    dpdata.System.register_data_type(
        DataType(property_name, np.ndarray, shape=(Axis.NFRAMES, 1), required=False),
        DataType("stru_id", np.ndarray, shape=(Axis.NFRAMES, 1), required=False),
    )
    systems: list[dpdata.System] = []
    for symbols, coords, property_value, row_idx in records:
        natoms = len(symbols)
        if coords.shape != (natoms, 3):
            raise ValueError(f"coords shape mismatch for row {row_idx}: {coords.shape}")
        atom_types = np.array([type_index[s] for s in symbols], dtype=np.int32)
        frame_data = {
            "orig": np.array([0, 0, 0], dtype=np.int32),
            "atom_names": type_map,
            "atom_numbs": [
                np.count_nonzero(atom_types == i) for i in range(len(type_map))
            ],
            "atom_types": atom_types,
            "cells": np.array(
                [[[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]]
            ),
            "nopbc": True,
            "coords": coords[np.newaxis, :, :].astype(np.float32),
            property_name: np.array([[property_value]], dtype=np.float32),
            "stru_id": np.array([[row_idx]], dtype=np.int64),
        }
        systems.append(dpdata.System(data=frame_data, type_map=type_map))

    n_total = len(systems)
    if n_total < 2:
        raise RuntimeError(f"Not enough usable samples: {n_total}")

    output_path = Path(output_dir).resolve()
    if output_path.exists() and any(output_path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory {output_path} is not empty. "
                "Use a fresh directory or request overwrite explicitly."
            )
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    rng = random.Random(split_seed)
    indices = list(range(n_total))
    rng.shuffle(indices)
    train_count = max(1, min(int(n_total * train_ratio), n_total - 1))

    ms_train = dpdata.MultiSystems()
    ms_valid = dpdata.MultiSystems()
    for idx in indices[:train_count]:
        ms_train.append(systems[idx])
    for idx in indices[train_count:]:
        ms_valid.append(systems[idx])

    train_dir = output_path / "train"
    valid_dir = output_path / "valid"
    ms_train.to_deepmd_npy_mixed(str(train_dir))
    ms_valid.to_deepmd_npy_mixed(str(valid_dir))

    train_systems = sorted(str(p) for p in train_dir.iterdir() if p.is_dir())
    valid_systems = sorted(str(p) for p in valid_dir.iterdir() if p.is_dir())

    return SmilesDataResult(
        output_dir=output_path,
        train_systems=train_systems,
        valid_systems=valid_systems,
        type_map=type_map,
        failed_rows=failed_rows,
        samples_used=n_total,
        skipped_zero=skipped_zero,
        skipped_overlap=skipped_overlap,
    )


def records_from_direct_data(
    data: dict[str, Any],
) -> tuple[list[_Record], list[dict[str, Any]]]:
    atoms = data.get("atoms")
    coordinates = data.get("coordinates")
    targets = data.get("target", data.get("targets"))
    if atoms is None or coordinates is None or targets is None:
        raise ValueError("Direct training data requires atoms, coordinates, and target")
    if not (len(atoms) == len(coordinates) == len(targets)):
        raise ValueError("atoms, coordinates, and target must have the same length")
    records = []
    rows = []
    for idx, (symbols, coords, target) in enumerate(
        zip(atoms, coordinates, targets, strict=True)
    ):
        records.append(
            (list(symbols), np.asarray(coords, dtype=np.float32), float(target), idx)
        )
        rows.append({"sample_id": idx, "target": float(target)})
    return records, rows


def predict_records_from_data(
    data: dict[str, Any] | str | Path,
    *,
    property_col: str | None = "Property",
    mol_dir: str | Path | None = None,
    mol_template: str = "id{row}.mol",
    smiles_col: str = "SMILES",
) -> tuple[list[list[str]], list[np.ndarray], list[dict[str, Any]]]:
    if isinstance(data, (str, Path)) or (isinstance(data, dict) and "dataset" in data):
        dataset = Path(data if isinstance(data, (str, Path)) else data["dataset"])
        mol_dir_value = (
            mol_dir
            if mol_dir is not None
            else data.get("mol_dir")
            if isinstance(data, dict)
            else None
        )
        smiles_col_value = (
            data.get("smiles_col", smiles_col) if isinstance(data, dict) else smiles_col
        )
        rows = _table_rows(dataset)
        if rows and property_col is not None:
            _find_column(list(rows[0].keys()), [property_col, "Property", "property"])
        smiles_column = None
        if mol_dir_value is None and rows:
            smiles_column = _find_column(
                list(rows[0].keys()), [smiles_col_value, "SMILES", "smi", "mol"]
            )
        atoms: list[list[str]] = []
        coords: list[np.ndarray] = []
        kept_rows: list[dict[str, Any]] = []
        for row_idx, row in enumerate(rows):
            if mol_dir_value is None:
                try:
                    symbols, coord = smiles_to_3d_coords(
                        row[smiles_column], random_seed=42 + row_idx
                    )
                except (RuntimeError, ValueError) as exc:
                    warnings.warn(
                        f"Skipping row {row_idx} during prediction because RDKit failed "
                        f"to generate coordinates: {exc}",
                        RuntimeWarning,
                    )
                    continue
            else:
                symbols, coord = read_structure_coords(
                    Path(mol_dir_value) / mol_template.format(row=row_idx)
                )
            atoms.append(symbols)
            coords.append(coord)
            kept_rows.append(dict(row))
        return atoms, coords, kept_rows

    atoms_raw = data.get("atoms")
    coords_raw = data.get("coordinates")
    if atoms_raw is None or coords_raw is None:
        raise ValueError("Prediction data requires atoms and coordinates")
    atoms = [list(symbols) for symbols in atoms_raw]
    coords = [np.asarray(coord, dtype=np.float32) for coord in coords_raw]
    if len(atoms) != len(coords):
        raise ValueError("atoms and coordinates must have the same length")
    rows = [{"sample_id": idx} for idx in range(len(atoms))]
    return atoms, coords, rows
