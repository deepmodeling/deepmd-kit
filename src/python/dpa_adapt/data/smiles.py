# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert molecular structures or SMILES strings and scalar labels to DeePMD systems."""

from __future__ import (
    annotations,
)

import csv
import json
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
    file_identity,
    staged_directory,
)
from dpa_adapt._validation import (
    label_name,
)
from dpa_adapt.data.labels import (
    METADATA,
    column_unit,
)
from dpa_adapt.data.loader import (
    _set_directories,
    _set_nframes,
)
from dpa_adapt.data.type_map import (
    validate_type_map,
)
from dpa_adapt.split import (
    partition,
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


def _parse_property_value(raw_value: object) -> tuple[float, str | None]:
    """Read one scalar with an optional assignment and unit, without conversion."""
    match = re.fullmatch(
        r"(?:[^\W\d]\w*\s*=\s*)?"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"\s*([^\W\d_]+(?:/[^\W\d_]+)*|%)?",
        str(raw_value).strip(),
    )
    if not match or not np.isfinite(value := float(match[1])):
        raise ValueError(f"Expected one finite scalar, got {raw_value!r}.")
    return value, match[2]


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


def _has_overlapping_atoms(coords: np.ndarray, tol: float) -> bool:
    if coords.shape[0] < 2:
        return False
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    return float(np.min(dist2)) < tol * tol


def _build_type_map_from_elements(used_elements: set[str]) -> list[str]:
    return [el for el in ELEMENTS if el in used_elements]


@dataclass(frozen=True)
class _Record:
    symbols: list[str]
    coordinates: np.ndarray
    value: float
    row: int
    group: str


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
                values = [None] * len(columns)
            if len(values) != len(columns):
                raise ValueError(
                    f"Row {index} has {len(values)} values for {len(columns)} columns."
                )
            row = dict(zip(columns, values, strict=True))
            source = (
                str(row[smiles_col] or "").strip()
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
    source: str | Path, seed: int, index: int, info: dict[str, Any]
) -> tuple[list[str], np.ndarray]:
    if isinstance(source, Path):
        symbols, coords = read_structure_coords(source.resolve(strict=True))
        info.update(hydrogens="as supplied", optimization="not requested")
    else:
        info.update(seed=seed + index, hydrogens="explicit")
        conformer = generate_conformer(source, random_seed=seed + index)
        info.update(smiles=conformer.smiles, optimization=conformer.optimization)
        symbols, coords = conformer.symbols, conformer.coordinates
    return symbols, _checked_coordinates(symbols, coords, index)


@dataclass
class _Molecules:
    """The row audit includes rejected inputs in original table order."""

    records: list[_Record]
    sources: list[Path]
    rows: list[dict[str, Any]] = field(default_factory=list)
    failed_rows: list[tuple[int, str, str]] = field(default_factory=list)
    unit: str | None = None


def _study_group(
    source: str | Path,
    row: dict[str, Any],
    info: dict[str, Any],
    smiles_col: str,
    group_col: str | None,
    assigned: dict[object, str],
) -> str:
    """Keep all references to a structure or molecule in a single partition."""
    index = info["row"]
    identities = []
    if isinstance(source, Path):
        identities.append(file_identity(source))
        try:
            smiles = row[_smiles_column(list(row), smiles_col)]
        except KeyError:
            smiles = None
        if smiles and (text := str(smiles).strip()):
            molecule = _molecule(text)
            if molecule is None:
                info["smiles_error"] = f"Invalid SMILES: {text!r}"
                warnings.warn(
                    f"Cannot identify row {index} by SMILES {text!r}. "
                    "Using the supplied group or structure file.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                info["smiles"] = molecule[1]
    if info.get("smiles"):
        identities.append(info["smiles"])
    if group_col is not None:
        field_name = _find_column(list(row), group_col)
        group = str(row[field_name]).strip() if row[field_name] is not None else ""
        if not group:
            raise ValueError(f"Missing group {field_name!r} at row {index}.")
    else:
        group = info.get("smiles") or assigned.get(identities[0], str(source))
    for identity in identities:
        if assigned.setdefault(identity, group) != group:
            raise ValueError(f"Conflicting groups for {source} at row {index}.")
    return group


def _records_from_table(
    dataset: str | Path | dict[str, Any],
    property_col: str,
    *,
    mol_dir: str | Path | None = None,
    mol_template: str = "id{row}.mol",
    smiles_col: str = "SMILES",
    overlap_tol: float = 1e-6,
    conformer_seed: int = 42,
    group_col: str | None = None,
) -> _Molecules:
    """Bind geometry and scalar to one original row before deciding inclusion."""
    if isinstance(dataset, dict):
        smiles_col = dataset.get("smiles_col", smiles_col)
    table = dataset["dataset"] if isinstance(dataset, dict) else dataset
    molecules = _Molecules([], [Path(table)])
    rows = _molecular_rows(dataset, mol_dir, mol_template, smiles_col, property_col)
    assigned = {}
    for index, row, source, target in rows:
        if isinstance(source, Path):
            molecules.sources.append(source)
        info: dict[str, Any] = {"row": index, "source": str(source)}
        molecules.rows.append(info)
        try:
            value, unit = _parse_property_value(target)
        except ValueError as error:
            info["label_error"] = str(error)
        else:
            if unit and molecules.unit and unit != molecules.unit:
                raise ValueError(
                    f"Expected {property_col} in {molecules.unit} at row {index}, got {unit}."
                )
            molecules.unit = unit or molecules.unit
            info["value"] = value
        try:
            symbols, coords = _row_coordinates(source, conformer_seed, index, info)
            if _has_overlapping_atoms(coords, overlap_tol):
                raise ValueError("Overlapping atoms")
        except (OSError, RuntimeError, ValueError) as error:
            info["structure_error"] = str(error)
        errors = [
            info[key] for key in ("label_error", "structure_error") if key in info
        ]
        if errors:
            molecules.failed_rows.append((index, str(source), ". ".join(errors)))
            continue

        group = _study_group(source, row, info, smiles_col, group_col, assigned)
        info["group"] = group
        molecules.records.append(_Record(symbols, coords, info["value"], index, group))
    if not molecules.rows:
        raise ValueError(f"No rows found in dataset: {table}")
    return molecules


@dataclass
class SmilesDataResult:
    output_dir: Path
    train_systems: list[str]
    valid_systems: list[str]
    test_systems: list[str]
    type_map: list[str]
    failed_rows: list[tuple[int, str, str]]
    samples_used: int
    manifest: Path


def _write_partition(
    molecules: _Molecules,
    groups: set[str],
    directory: Path,
    property_name: str,
    type_index: dict[str, int],
) -> list[str]:
    """Write equal-width frames in original row and atom order."""
    from dpdata.system import (
        load_format,
    )

    widths: dict[int, list[_Record]] = {}
    for record in molecules.records:
        if record.group in groups:
            widths.setdefault(len(record.symbols), []).append(record)

    fmt = load_format("deepmd/npy/mixed")
    for atoms, records in widths.items():
        path = directory / str(atoms)
        types = [[type_index[s] for s in r.symbols] for r in records]
        fmt.to_system(
            {
                "real_atom_names": list(type_index),
                "real_atom_types": np.asarray(types, dtype=np.int64),
                "atom_types": np.zeros(atoms, dtype=np.int64),
                "coords": np.stack([r.coordinates for r in records]),
                "nopbc": True,
                "cells": np.tile(
                    100.0 * np.eye(3, dtype=np.float64), (len(records), 1, 1)
                ),
            },
            str(path),
        )
        units = {property_name: molecules.unit} if molecules.unit else {}
        metadata = {"groups": [r.group for r in records], "units": units}
        (path / METADATA).write_text(json.dumps(metadata, indent=2))
        start = 0
        for folder in _set_directories(path):
            count = _set_nframes(folder)
            if count is None:
                raise FileNotFoundError(f"Missing coordinates in {folder}.")
            frames = records[start : start + count]
            np.save(
                folder / f"{property_name}.npy", np.array([[r.value] for r in frames])
            )
            np.save(folder / "stru_id.npy", np.array([[r.row] for r in frames]))
            for i, record in enumerate(frames):
                molecules.rows[record.row].update(
                    system=str(path.relative_to(directory.parent)), frame=start + i
                )
            start += count
        if start != len(records):
            raise ValueError(f"Expected {len(records)} rows in {path}, wrote {start}.")
    return sorted(map(str, widths))


def smiles_to_npy(
    data: dict[str, Any] | str | Path,
    *,
    output_dir: str | Path,
    property_name: str = "Property",
    property_col: str = "Property",
    train_ratio: float = 0.9,
    test_ratio: float = 0.0,
    group_col: str | None = None,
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
    index, excluding the header. For direct input, ``stru_id`` is the
    zero-based sample index.

    Parameters
    ----------
    data
        A CSV or .xlsx file, a dictionary with a ``dataset`` path, or a
        dictionary containing ``atoms``, ``coordinates`` and ``target`` (or
        ``targets``). A table dictionary can also provide ``smiles_col``
        and a default ``mol_dir``.
    output_dir
        Root directory for training, validation and optional test systems.
    property_name
        Name of the property label (stored as ``set.*/{property_name}.npy``).
    property_col
        Table column containing the target value.
    train_ratio
        Fraction of groups to train on after reserving the test groups.
    test_ratio
        Fraction of groups held out from training and validation.
    group_col
        Explicit table identifier for all conformers of a molecule. When
        available, canonical SMILES identify a molecule across files.
        For direct data, provide ``groups`` in the dictionary to associate
        multiple conformers.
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
        Replace the directory after staging all partitions and the row manifest.

    Returns
    -------
    SmilesDataResult
    """
    label_name(property_name)
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must lie between 0 and 1, got {train_ratio}.")
    if not np.isfinite(overlap_tol) or overlap_tol <= 0:
        raise ValueError("Expected a finite positive overlap tolerance.")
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
            group_col=group_col,
        )
    else:
        molecules = _direct_records(data, overlap_tol)
    molecules.unit = column_unit(property_name, {property_name: molecules.unit})

    for row_idx, source, error in molecules.failed_rows:
        warnings.warn(
            f"Skipping row {row_idx}: {source!r} — {error}",
            RuntimeWarning,
        )

    records = molecules.records
    used_elements = {symbol for record in records for symbol in record.symbols}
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

    groups = partition(
        [record.group for record in records],
        test_size=test_ratio,
        valid_size=1 - train_ratio,
        seed=split_seed,
    )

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
        partitions = {}
        for name, selected in zip(("train", "valid", "test"), groups, strict=True):
            folders = _write_partition(
                molecules, selected, stage / name, property_name, type_index
            )
            partitions[name] = [str(output_path / name / folder) for folder in folders]
        manifest = {
            "table": str(molecules.sources[0]) if molecules.sources else None,
            "sheet_index": 0
            if molecules.sources and molecules.sources[0].suffix.lower() == ".xlsx"
            else None,
            "property": property_name,
            "column": property_col,
            "unit": molecules.unit,
            "split_seed": split_seed,
            "rows": molecules.rows,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))

    return SmilesDataResult(
        output_dir=output_path,
        train_systems=partitions["train"],
        valid_systems=partitions["valid"],
        test_systems=partitions["test"],
        type_map=type_map,
        failed_rows=molecules.failed_rows,
        samples_used=n_total,
        manifest=output_path / "manifest.json",
    )


def _direct_records(data: dict[str, Any], overlap_tol: float) -> _Molecules:
    atoms = data.get("atoms")
    coordinates = data.get("coordinates")
    targets = data.get("target", data.get("targets"))
    if atoms is None or coordinates is None or targets is None:
        raise ValueError("Direct training data requires atoms, coordinates, and target")
    groups = data.get("groups", [str(i) for i in range(len(atoms))])
    if not (len(atoms) == len(coordinates) == len(targets) == len(groups)):
        raise ValueError(
            "atoms, coordinates, target and groups must have the same length"
        )
    molecules = _Molecules([], [], unit=data.get("unit"))
    for idx, (symbols, coords, target, group) in enumerate(
        zip(atoms, coordinates, targets, groups, strict=True)
    ):
        value = float(target)
        if not np.isfinite(value):
            raise ValueError(f"Expected a finite target at row {idx}, got {target!r}.")
        symbols = list(symbols)
        coords = _checked_coordinates(
            symbols, np.asarray(coords, dtype=np.float64), idx
        )
        if _has_overlapping_atoms(coords, overlap_tol):
            raise ValueError(f"Overlapping atoms at row {idx}.")
        molecules.records.append(_Record(symbols, coords, value, idx, group))
        molecules.rows.append({"row": idx, "value": value, "group": group})
    return molecules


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
                symbols, coord = _row_coordinates(source, 42, row_idx, {})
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
            kept_rows.append({**row, "sample_id": row_idx})
        return atoms, coords, kept_rows

    atoms_raw = data.get("atoms")
    coords_raw = data.get("coordinates")
    if atoms_raw is None or coords_raw is None:
        raise ValueError("Prediction data requires atoms and coordinates")
    atoms = [list(symbols) for symbols in atoms_raw]
    if len(atoms) != len(coords_raw):
        raise ValueError("atoms and coordinates must have the same length")
    coords = [
        _checked_coordinates(symbols, np.asarray(coord, dtype=np.float64), index)
        for index, (symbols, coord) in enumerate(zip(atoms, coords_raw, strict=True))
    ]
    rows = [{"sample_id": idx} for idx in range(len(atoms))]
    return atoms, coords, rows
