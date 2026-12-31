# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert molecular structures or SMILES strings and scalar labels to DeePMD systems."""

from __future__ import (
    annotations,
)

import csv
import random
import re
import warnings
from contextlib import (
    closing,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)
from zipfile import (
    BadZipFile,
)

import numpy as np
from dpdata.periodic_table import (
    ELEMENTS,
)

from deepmd.files import (
    check_directory_inputs,
    staged_directory,
)
from dpa_adapt._validation import (
    label_name,
)
from dpa_adapt.data.loader import (
    _set_directories,
    _set_nframes,
)
from dpa_adapt.data.type_map import (
    validate_type_map,
)

if TYPE_CHECKING:
    from collections.abc import (
        Generator,
        Iterator,
        Sequence,
    )


def _find_column(columns: list[str], *choices: str) -> str:
    """Match normalized names in priority order and retain the original key."""
    for choice in choices:
        key = choice.strip().casefold()
        matches = [col for col in columns if col.strip().casefold() == key]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous column {choice!r} in {columns}.")
        if matches:
            return matches[0]
    raise KeyError(f"None of columns {choices} found in {columns}")


def _smiles_column(columns: list[str], preferred: str) -> str:
    return _find_column(columns, preferred, "SMILES", "smi", "mol")


def _table_rows(dataset: str | Path) -> Generator[Sequence[Any]]:
    """Read the original header and rows in order without renaming columns."""
    path = Path(dataset)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        from openpyxl import (
            load_workbook,
        )

        with (
            path.open("rb") as stream,
            closing(load_workbook(stream, read_only=True, data_only=True)) as workbook,
        ):
            yield from workbook.worksheets[0].values
    else:
        with path.open(newline="", encoding="utf-8") as stream:
            yield from csv.reader(stream)


def is_molecular_table(path: str | Path, smiles_col: str = "SMILES") -> bool:
    """Detect SMILES from the header without reading data rows."""
    suffix = Path(path).suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xls"}:
        return False
    try:
        with closing(_table_rows(path)) as rows:
            columns = list(map(str, next(rows, ())))
    except (ImportError, OSError, ValueError, csv.Error, BadZipFile):
        return False
    if suffix == ".csv" and any(
        not col.strip() or not col.strip().isprintable() for col in columns
    ):
        return False
    try:
        _smiles_column(columns, smiles_col)
    except KeyError:
        return False
    return True


def _parse_property_value(raw_value: object) -> float:
    """Read one scalar with an optional assignment and unit, without conversion."""
    match = re.fullmatch(
        r"(?:[^\W\d]\w*\s*=\s*)?"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"(?:\s*[^\W\d_]+(?:/[^\W\d_]+)*|\s*%)?",
        str(raw_value).strip(),
    )
    if not match or not np.isfinite(value := float(match[1])):
        raise ValueError(f"Expected one finite scalar, got {raw_value!r}.")
    return value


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

    return _conformer_coords(mol, str(structure_path))


def _conformer_coords(mol: Any, source: str) -> tuple[list[str], np.ndarray]:
    """Return elements and coordinates in the conformer's atom order."""
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    for symbol in symbols:
        if symbol not in ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r} in {source}")
    return symbols, np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)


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
    if status:
        reason = "did not converge" if status > 0 else "was unavailable"
        warnings.warn(
            f"Using the generated conformer for {smiles!r}. Optimization {reason}.",
            RuntimeWarning,
            stacklevel=2,
        )

    return _conformer_coords(mol, f"SMILES {smiles!r}")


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


def _molecular_rows(
    data: str | Path | dict[str, Any],
    mol_dir: str | Path | None,
    mol_template: str,
    smiles_col: str,
    property_col: str | None,
) -> Iterator[tuple[int, dict[str, Any], str | Path, Any]]:
    """Pair each original table row with a SMILES string or a structure file."""
    if isinstance(data, dict):
        if mol_dir is None:
            mol_dir = data.get("mol_dir")
        smiles_col = data.get("smiles_col", smiles_col)
        data = data["dataset"]
    with closing(_table_rows(data)) as rows:
        columns = list(map(str, next(rows, ())))
        if not columns:
            return
        if property_col is not None:
            property_col = _find_column(columns, property_col)
        if mol_dir is None:
            smiles_col = _smiles_column(columns, smiles_col)
        for index, values in enumerate(rows):
            if not values:
                continue
            if len(values) != len(columns):
                raise ValueError(
                    f"Row {index} has {len(values)} values for {len(columns)} columns."
                )
            row = dict(zip(columns, values, strict=True))
            source = (
                str(row[smiles_col])
                if mol_dir is None
                else Path(mol_dir) / mol_template.format(row=index)
            )
            target = row[property_col] if property_col is not None else None
            yield index, row, source, target


def _checked_coordinates(
    symbols: list[str], coords: np.ndarray, index: int
) -> np.ndarray:
    """Require one finite Cartesian triple per atom at the storage precision."""
    if not symbols or coords.shape != (len(symbols), 3):
        raise ValueError(
            f"Invalid atom count or coords shape at row {index}: {coords.shape}"
        )
    if not np.isfinite(coords).all():
        raise ValueError(f"Expected finite coordinates at row {index}.")
    return coords


def _row_coordinates(
    source: str | Path, seed: int, index: int
) -> tuple[list[str], np.ndarray]:
    if isinstance(source, Path):
        symbols, coords = read_structure_coords(source.resolve(strict=True))
    else:
        symbols, coords = smiles_to_3d_coords(source, random_seed=seed + index)
    return symbols, _checked_coordinates(symbols, coords, index)


@dataclass
class _Molecules:
    """Usable frames and all input paths, including those of rejected rows."""

    records: list[_Record]
    sources: list[Path]
    failed_rows: list[tuple[int, str, str]] = field(default_factory=list)
    skipped_zero: int = 0
    skipped_overlap: int = 0


def _records_from_table(
    dataset: str | Path | dict[str, Any],
    property_col: str,
    *,
    mol_dir: str | Path | None = None,
    mol_template: str = "id{row}.mol",
    smiles_col: str = "SMILES",
    overlap_tol: float = 1e-6,
    conformer_seed: int = 42,
) -> _Molecules:
    """Filter labeled rows while preserving their original table indices."""
    table = dataset["dataset"] if isinstance(dataset, dict) else dataset
    molecules = _Molecules([], [Path(table)])
    rows = _molecular_rows(dataset, mol_dir, mol_template, smiles_col, property_col)
    for index, _, source, target in rows:
        if isinstance(source, Path):
            molecules.sources.append(source)
        try:
            value = _parse_property_value(target)
            symbols, coords = _row_coordinates(source, conformer_seed, index)
        except (OSError, RuntimeError, ValueError) as exc:
            molecules.failed_rows.append((index, str(source), str(exc)))
            continue
        if np.allclose(coords, 0.0):
            molecules.skipped_zero += 1
        elif _has_overlapping_atoms(coords, overlap_tol):
            molecules.skipped_overlap += 1
        else:
            molecules.records.append((symbols, coords, value, index))
    if not (
        molecules.records
        or molecules.failed_rows
        or molecules.skipped_zero
        or molecules.skipped_overlap
    ):
        raise ValueError(f"No rows found in dataset: {dataset}")
    return molecules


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


def _write_partition(
    records: list[_Record],
    indices: list[int],
    directory: Path,
    property_name: str,
    type_index: dict[str, int],
) -> list[str]:
    """Group by atom count and first occurrence of each molecular formula."""
    from dpdata.system import (
        load_format,
    )

    groups: dict[int, dict[tuple[str, ...], list[_Record]]] = {}
    for index in indices:
        symbols = records[index][0]
        formulas = groups.setdefault(len(symbols), {})
        formulas.setdefault(tuple(sorted(symbols)), []).append(records[index])

    fmt = load_format("deepmd/npy/mixed")
    for atoms, formulas in groups.items():
        size = sum(map(len, formulas.values()))
        coords = np.empty((size, atoms, 3), dtype=np.float64)
        types = np.empty((size, atoms), dtype=np.int64)
        labels = np.empty((size, 1), dtype=np.float64)
        rows = np.empty((size, 1), dtype=np.int64)
        start = 0
        for frames in formulas.values():
            stop = start + len(frames)
            for i, (symbols, xyz, target, row) in enumerate(frames, start):
                coords[i] = xyz
                types[i] = [type_index[symbol] for symbol in symbols]
                labels[i] = target
                rows[i] = row
            # dpdata aligns atoms by stable type order only when the source
            # orders of frames with the same formula disagree.
            if np.any(types[start:stop] != types[start]):
                order = np.argsort(types[start:stop], axis=1, kind="stable")
                coords[start:stop] = np.take_along_axis(
                    coords[start:stop], order[..., None], axis=1
                )
                types[start:stop] = np.sort(types[start])
            start = stop

        path = directory / str(atoms)
        fmt.to_system(
            {
                "real_atom_names": list(type_index),
                "real_atom_types": types,
                "atom_types": np.zeros(atoms, dtype=np.int64),
                "coords": coords,
                "nopbc": True,
                "cells": np.tile(100.0 * np.eye(3, dtype=np.float64), (size, 1, 1)),
            },
            str(path),
        )
        start = 0
        for folder in _set_directories(path):
            count = _set_nframes(folder)
            if count is None:
                raise FileNotFoundError(f"Missing coordinates in {folder}.")
            stop = start + count
            np.save(folder / f"{property_name}.npy", labels[start:stop])
            np.save(folder / "stru_id.npy", rows[start:stop])
            start = stop
    return sorted(map(str, groups))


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
    """Convert a molecular table or labeled structures to ``deepmd/npy``.

    In a table, ``{row}`` and ``stru_id`` use the original zero-based row
    index, excluding the header. Only table inputs are filtered for all-zero
    coordinates and overlapping atoms. For direct input, ``stru_id`` is the
    zero-based sample index.

    Parameters
    ----------
    data
        A CSV or .xlsx file, a dictionary with a ``dataset`` path, or a
        dictionary containing ``atoms``, ``coordinates`` and ``target`` (or
        ``targets``). A table dictionary can also provide ``smiles_col``
        and a default ``mol_dir``.
    output_dir
        Root directory for ``train/`` and ``valid/`` subdirectories.
    property_name
        Name of the property label (stored as ``set.*/{property_name}.npy``).
    property_col
        Table column containing the target value.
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
        Table column containing SMILES strings.
    overlap_tol
        Minimum inter-atomic distance (Å) below which a structure is rejected.
    split_seed : int, optional
        Random seed for train/valid splitting. Defaults to 42.
    conformer_seed : int, optional
        Random seed for RDKit 3D conformer generation. Defaults to 42.
    overwrite
        If True, replace the output directory once both partitions are complete.

    Returns
    -------
    SmilesDataResult
    """
    label_name(property_name)
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must lie between 0 and 1, got {train_ratio}.")
    if split_seed is None:
        split_seed = 42
    if conformer_seed is None:
        conformer_seed = 42

    if isinstance(data, (str, Path)) or "dataset" in data:
        molecules = _records_from_table(
            data,
            property_col,
            mol_dir=mol_dir,
            mol_template=mol_template,
            smiles_col=smiles_col,
            overlap_tol=overlap_tol,
            conformer_seed=conformer_seed,
        )
    else:
        records, _ = records_from_direct_data(data)
        molecules = _Molecules(records, [])

    for row_idx, source, error in molecules.failed_rows:
        warnings.warn(
            f"Skipping row {row_idx}: {source!r} — {error}",
            RuntimeWarning,
        )

    records = molecules.records
    used_elements = {symbol for symbols, _, _, _ in records for symbol in symbols}
    if type_map is None:
        type_map = _build_type_map_from_elements(used_elements)
    missing = used_elements.difference(type_map)
    if missing:
        raise ValueError(f"Elements absent from the type map: {sorted(missing)}.")
    if not type_map:
        raise RuntimeError("No usable elements found after filtering.")
    validate_type_map(type_map)
    type_index = {el: i for i, el in enumerate(type_map)}

    n_total = len(records)
    if n_total < 2:
        raise RuntimeError(f"Not enough usable samples: {n_total}")

    rng = random.Random(split_seed)
    indices = list(range(n_total))
    rng.shuffle(indices)
    train_count = max(1, min(int(n_total * train_ratio), n_total - 1))

    output_path = Path(output_dir).resolve()
    check_directory_inputs(
        [Path(output_dir)], (path for path in molecules.sources if path.exists())
    )
    if output_path.exists() and (
        not output_path.is_dir() or (not overwrite and any(output_path.iterdir()))
    ):
        raise FileExistsError(
            f"Expected an empty output directory at {output_path}. "
            "Use a fresh directory or request overwrite explicitly."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(output_path) as stage:
        train = _write_partition(
            records, indices[:train_count], stage / "train", property_name, type_index
        )
        valid = _write_partition(
            records, indices[train_count:], stage / "valid", property_name, type_index
        )

    return SmilesDataResult(
        output_dir=output_path,
        train_systems=[str(output_path / "train" / name) for name in train],
        valid_systems=[str(output_path / "valid" / name) for name in valid],
        type_map=type_map,
        failed_rows=molecules.failed_rows,
        samples_used=n_total,
        skipped_zero=molecules.skipped_zero,
        skipped_overlap=molecules.skipped_overlap,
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
        value = float(target)
        if not np.isfinite(value):
            raise ValueError(f"Expected a finite target at row {idx}, got {target!r}.")
        symbols = list(symbols)
        coords = _checked_coordinates(
            symbols, np.asarray(coords, dtype=np.float32), idx
        )
        records.append((symbols, coords, value, idx))
        rows.append({"sample_id": idx, "target": value})
    return records, rows


def predict_records_from_data(
    data: dict[str, Any] | str | Path,
    *,
    property_col: str | None = "Property",
    mol_dir: str | Path | None = None,
    mol_template: str = "id{row}.mol",
    smiles_col: str = "SMILES",
) -> tuple[list[list[str]], list[np.ndarray], list[dict[str, Any]]]:
    """Read unlabeled inputs with ``property_col=None`` or verify a label column.

    Keep the original row for each successful conformer. Failed SMILES are
    skipped with a warning. Errors reading pre-generated files propagate.
    """
    if isinstance(data, (str, Path)) or "dataset" in data:
        rows = _molecular_rows(data, mol_dir, mol_template, smiles_col, property_col)
        atoms: list[list[str]] = []
        coords: list[np.ndarray] = []
        kept_rows: list[dict[str, Any]] = []
        for row_idx, row, source, _ in rows:
            try:
                symbols, coord = _row_coordinates(source, 42, row_idx)
            except (RuntimeError, ValueError) as exc:
                if isinstance(source, Path):
                    raise
                warnings.warn(
                    f"Skipping row {row_idx} during prediction because RDKit failed "
                    f"to generate coordinates: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            atoms.append(symbols)
            coords.append(coord)
            kept_rows.append(dict(row))
        return atoms, coords, kept_rows

    atoms_raw = data.get("atoms")
    coords_raw = data.get("coordinates")
    if atoms_raw is None or coords_raw is None:
        raise ValueError("Prediction data requires atoms and coordinates")
    atoms = [list(symbols) for symbols in atoms_raw]
    if len(atoms) != len(coords_raw):
        raise ValueError("atoms and coordinates must have the same length")
    coords = [
        _checked_coordinates(symbols, np.asarray(coord, dtype=np.float32), index)
        for index, (symbols, coord) in enumerate(zip(atoms, coords_raw, strict=True))
    ]
    rows = [{"sample_id": idx} for idx in range(len(atoms))]
    return atoms, coords, rows
