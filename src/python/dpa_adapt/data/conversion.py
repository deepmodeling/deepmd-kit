# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert molecular tables, structure files and frame labels to DeePMD arrays."""

from __future__ import (
    annotations,
)

import glob as _glob
import json
import logging
import os
import shutil
import tempfile
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.data.paths import (
    system_files,
)
from deepmd.files import (
    check_directory_inputs,
    check_output_paths,
    publish_dataset,
)
from dpa_adapt._validation import (
    label_key,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    _check_frame_axis,
    _npy_types,
    _set_directories,
    _set_nframes,
    read_system,
)
from dpa_adapt.data.smiles import (
    _molecular_rows,
    is_molecular_table,
    smiles_to_npy,
)
from dpa_adapt.data.type_map import (
    remap_atom_types,
    validate_type_map,
)
from dpa_adapt.data.validate import (
    check_data,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

_LOG = logging.getLogger("dpa_adapt")


def _system_roots(targets: dict[Path, Path]) -> set[Path]:
    """Return all input and output system directories in the conversion."""
    return set(targets).union(
        path.resolve() for path in targets.values() if path.is_dir()
    )


def _check_system_entry(path: Path, systems: set[Path]) -> None:
    """Creating a set directory or marker changes the containing system."""
    for parent in path.parents:
        if parent not in systems:
            continue
        name = path.relative_to(parent).parts[0]
        if name.startswith("set.") or name.endswith(".raw") or name == "nopbc":
            raise ValueError(f"Output {path} conflicts with system {parent}.")


def _structure_paths(systems: Iterable[Path]) -> Iterator[Path]:
    """Include the real files read through raw and NPY dataset directories."""
    for system in systems:
        yield system
        if system.is_dir():
            yield from system.glob("*.raw")
            yield from system.glob("set.*")
        yield from system_files([str(system)])


def convert(
    input_path: str | Path,
    output_dir: str,
    *,
    fmt: str | None = None,
    type_map: list[str] | None = None,
    property_name: str = "Property",
    property_col: str = "Property",
    train_ratio: float = 0.9,
    smiles_col: str = "SMILES",
    mol_dir: str | None = None,
    mol_template: str = "id{row}.mol",
    split_seed: int | None = None,
    conformer_seed: int | None = None,
    overwrite: bool = False,
    validate: bool = True,
    strict: bool = False,
    verbose: bool = True,
) -> dict:
    """Convert any supported input to ``deepmd/npy``, auto-detecting the format.

    Explicit ``fmt`` takes precedence. A CSV or .xlsx table with a
    ``smiles_col``, SMILES, smi or mol column uses molecular conversion.
    Column matching ignores case and surrounding whitespace. For a table
    without SMILES, set ``fmt="smiles"`` and ``mol_dir`` to use existing
    structures. The result includes the training and validation systems.

    A DeePMD NPY system retains its sets and array columns. Other structure
    formats are read with dpdata. For a glob, mirror the input tree
    under ``output_dir`` and record each match in ``manifest.json``. Files
    in one directory must have distinct stems because both ``a.xyz`` and
    ``a.sdf`` map to ``a/``. The returned dictionary identifies the method
    and output paths. Each destination system must be empty unless
    ``overwrite=True`` permits replacing its sets and type files.
    """
    conversion = Conversion(
        input_path, output_dir, fmt, mol_dir, mol_template, smiles_col
    )
    return conversion.run(
        type_map=type_map,
        property_name=property_name,
        property_col=property_col,
        train_ratio=train_ratio,
        split_seed=split_seed,
        conformer_seed=conformer_seed,
        validate=validate,
        strict=strict,
        overwrite=overwrite,
        verbose=verbose,
    )


class Conversion:
    """Bind the input selection and output locations before opening a CLI log."""

    def __init__(
        self,
        input_path: str | Path,
        output_dir: str,
        fmt: str | None,
        mol_dir: str | None,
        mol_template: str,
        smiles_col: str,
    ) -> None:
        self.input_path = str(input_path)
        self.output_dir = Path(output_dir)
        check_directory_inputs([self.output_dir], ())
        self.root = self.output_dir.resolve()
        self.fmt = fmt or "auto"
        self.mol_dir = mol_dir
        self.mol_template = mol_template
        self.smiles_col = smiles_col
        table = (
            is_molecular_table(input_path, smiles_col)
            if fmt is None
            else fmt.lower() == "smiles"
        )
        self.structures = None if table else _structure_targets(input_path, self.root)

    def check_log(self, log_path: str) -> None:
        """Protect existing inputs, generated files and declared structure paths."""
        log = Path(log_path)
        absolute = log.absolute()
        resolved = log.resolve()
        root = self.root
        check_output_paths([log], [root])
        if self.structures is None:
            if absolute.is_relative_to(root) or resolved.is_relative_to(root):
                raise ValueError(f"Log {log} conflicts with molecular output {root}.")
            log_parent = next(p for p in absolute.parents if p.exists())
            check_directory_inputs([root], [log_parent])
            check_output_paths([log], [self.input_path])
            if log.exists():
                check_output_paths([log], root.rglob("*"))
            if self.mol_dir is not None:
                rows = _molecular_rows(
                    self.input_path,
                    self.mol_dir,
                    self.mol_template,
                    self.smiles_col,
                    None,
                )
                check_output_paths([log], (source for _, _, source, _ in rows))
            return
        targets, _, manifest = self.structures
        if manifest is not None:
            check_output_paths([log], [manifest])
        check_output_paths([log], _structure_paths(chain(targets, targets.values())))
        systems = _system_roots(targets)
        _check_system_entry(absolute, systems)
        _check_system_entry(resolved, systems)

    def run(
        self,
        *,
        type_map: list[str] | None,
        property_name: str,
        property_col: str,
        train_ratio: float,
        split_seed: int | None,
        conformer_seed: int | None,
        validate: bool,
        strict: bool,
        overwrite: bool,
        verbose: bool,
    ) -> dict:
        """Convert the selected inputs without rescanning a mutable directory."""
        if self.structures is not None:
            return self._convert_structures(type_map, validate, strict, overwrite)
        result = smiles_to_npy(
            data=self.input_path,
            mol_dir=self.mol_dir,
            output_dir=self.output_dir,
            property_name=property_name,
            property_col=property_col,
            type_map=type_map,
            train_ratio=train_ratio,
            smiles_col=self.smiles_col,
            mol_template=self.mol_template,
            split_seed=split_seed,
            conformer_seed=conformer_seed,
            overwrite=overwrite,
        )
        converted = {
            "method": "smiles",
            "train_systems": result.train_systems,
            "valid_systems": result.valid_systems,
            "type_map": result.type_map,
            "samples_used": result.samples_used,
            "failed_rows": result.failed_rows,
            "skipped_zero": result.skipped_zero,
            "skipped_overlap": result.skipped_overlap,
        }
        if verbose:
            _LOG.info("Converted molecules: %s", converted["samples_used"])
            _LOG.info("Failed rows: %s", len(converted["failed_rows"]))
        return converted

    def _convert_structures(
        self,
        type_map: list[str] | None,
        validate: bool,
        strict: bool,
        overwrite: bool,
    ) -> dict:
        """Prepare all successful systems and their manifest before publication."""
        assert self.structures is not None
        targets, skipped, manifest = self.structures
        root = self.root
        fmt = self.fmt
        if type_map is not None:
            validate_type_map(type_map)
        _check_structure_outputs(targets, overwrite, manifest)
        workspace = root if root.is_dir() else root.parent
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workspace, prefix=".convert-") as tmp:
            changes: dict[Path, Path | None] = {}
            converted = []
            for index, (output, source) in enumerate(targets.items()):
                stage = Path(tmp) / str(index)
                try:
                    _write_structure(source, stage, fmt, type_map, validate, strict)
                except (DPADataError, OSError, ValueError) as exc:
                    if strict or manifest is None:
                        raise
                    _LOG.warning("[convert] skipping %s: %s", source, exc)
                    skipped.append({"input": str(source), "error": str(exc)})
                    continue
                changes.update(_structure_entries(stage, output))
                converted.append({"input": str(source), "output": str(output)})

            if manifest is not None:
                summary = {
                    "glob_pattern": self.input_path,
                    "fmt": fmt,
                    "type_map": type_map,
                    "converted": converted,
                    "skipped": skipped,
                }
                report = Path(tmp) / manifest.name
                report.write_text(json.dumps(summary, indent=2))
                changes[manifest] = report

            for folder in {path.parent for path in changes}:
                if folder in changes or any(
                    parent in changes for parent in folder.parents
                ):
                    raise ValueError(f"Overlapping output systems at {folder}.")
                folder.mkdir(parents=True, exist_ok=True)
            publish_dataset(changes, workspace)

        if manifest is None:
            return {"method": "dpdata", "output_dir": str(root)}
        _LOG.info(
            "[convert] %d converted, %d skipped — manifest: %s",
            len(converted),
            len(skipped),
            manifest,
        )
        return {
            "method": "batch_dpdata",
            "output_dirs": [item["output"] for item in converted],
            "manifest": str(manifest),
        }


def _structure_entries(stage: Path, output: Path) -> dict[Path, Path | None]:
    """Retire stale sets and boundary flags while preserving unrelated files."""
    entries: dict[Path, Path | None] = {}
    for path in output.glob("set.*"):
        if not path.is_dir() or (
            any(path.iterdir()) and not (path / "coord.npy").is_file()
        ):
            raise FileExistsError(f"Refusing to replace a non-system set at {path}.")
        entries[path] = None
    for name in ("nopbc", "type_map.raw"):
        if (output / name).is_file():
            entries[output / name] = None
    for path in stage.iterdir():
        target = output / path.name
        if target.exists() and target.is_dir() != path.is_dir():
            raise FileExistsError(f"Unexpected output type at {target}.")
        entries[target] = path
    return entries


def _check_structure_outputs(
    targets: dict[Path, Path], overwrite: bool, manifest: Path | None = None
) -> None:
    """Check every input and destination before converting any system."""
    outputs = list(targets)
    systems = _system_roots(targets)
    if manifest is not None:
        outputs.append(manifest)
    for folder in targets:
        _check_system_entry(folder, systems)
        if not folder.exists():
            continue
        if not folder.is_dir() or (not overwrite and any(folder.iterdir())):
            raise FileExistsError(
                f"Use an empty directory for the output system at {folder}."
            )
        outputs.extend(folder.glob("*.raw"))
    inputs = list(_structure_paths(targets.values()))
    check_directory_inputs(targets, (path for path in inputs if path.exists()))
    check_output_paths(outputs, inputs)
    if (
        manifest is not None
        and os.path.lexists(manifest)
        and (not overwrite or not manifest.is_file())
    ):
        raise FileExistsError(
            f"Manifest {manifest} exists. Use a fresh output directory."
        )


def _copy_npy(
    source: Path, folders: list[Path], stage: Path, type_map: list[str] | None
) -> None:
    """Preserve set boundaries, array precision, conditions and arbitrary labels."""
    names, static = _npy_types(source)
    stage.mkdir()
    if (source / "nopbc").is_file():
        shutil.copyfile(source / "nopbc", stage / "nopbc")
    if type_map is None:
        shutil.copyfile(source / "type.raw", stage / "type.raw")
        if names:
            shutil.copyfile(source / "type_map.raw", stage / "type_map.raw")
    else:
        (stage / "type_map.raw").write_text("\n".join(type_map) + "\n")
        types = remap_atom_types(static, names, type_map)
        np.savetxt(stage / "type.raw", types, fmt="%d")
    if not folders:
        raise DPADataError(f"No set.* directories in {source}.")
    for folder in folders:
        output = stage / folder.name
        output.mkdir()
        count = _set_nframes(folder)
        if count is None:
            raise DPADataError(f"Missing coordinates in {folder}.")
        for path in folder.glob("*.npy"):
            values = np.load(path, mmap_mode="r")
            _check_frame_axis(path, values, count)
            if path.name == "real_atom_types.npy" and type_map is not None:
                types = remap_atom_types(values, names, type_map)
                np.save(output / path.name, types)
            else:
                shutil.copyfile(path, output / path.name)


def _write_structure(
    source: Path,
    stage: Path,
    fmt: str,
    type_map: list[str] | None,
    validate: bool,
    strict: bool,
) -> None:
    """Validate the complete on-disk system before changing any output."""
    folders = _set_directories(source) if source.is_dir() else []
    if fmt.lower() in {"deepmd/npy", "deepmd/comp"} or (
        fmt == "auto" and folders and (source / "type.raw").is_file()
    ):
        _copy_npy(source, folders, stage, type_map)
    else:
        system = read_system(str(source), fmt, type_map)
        validate_type_map(system.data["atom_names"])
        system.to("deepmd/npy", str(stage))
    if validate:
        loaded = read_system(str(stage), "deepmd/npy")
        for issue in check_data(loaded, strict=strict):
            _LOG.warning("[Validation] %s: %s", source, issue.description)


def _glob_base(pattern: str) -> Path:
    """The fixed (non-wildcard) directory prefix of a glob pattern.

    Used to compute each match's path relative to the part of the pattern the
    user actually typed, so the output tree mirrors the input tree. For
    ``./calcs/**/OUTCAR`` the base is ``./calcs``.
    """
    base_parts: list[str] = []
    for part in Path(pattern).parts:
        if _glob.has_magic(part):
            break
        base_parts.append(part)
    return Path(*base_parts)


def _structure_targets(
    glob_pattern: str | Path, output_root: Path
) -> tuple[dict[Path, Path], list[dict[str, str]], Path | None]:
    """Select the single output or mirror a glob by relative directory and stem."""
    if isinstance(glob_pattern, Path) or not _glob.has_magic(glob_pattern):
        return {output_root: Path(glob_pattern)}, [], None
    base = _glob_base(glob_pattern)
    matches = sorted(_glob.glob(glob_pattern, recursive=True))
    if not matches:
        raise FileNotFoundError(f"No files matched pattern: {glob_pattern}")

    skipped = []

    targets: dict[Path, Path] = {}
    for input_path in matches:
        in_path = Path(input_path)
        if not in_path.is_file():
            skipped.append(
                {
                    "input": str(in_path),
                    "error": "matched path is not a file",
                }
            )
            continue
        rel = in_path.relative_to(base)
        target = output_root / rel.parent / in_path.stem
        check_directory_inputs([target, *(output_root / p for p in rel.parents)], ())
        target = target.resolve()
        if not target.is_relative_to(output_root):
            raise ValueError(f"Output for {in_path} escapes {output_root}.")
        if target in targets:
            raise ValueError(
                f"Inputs {targets[target]} and {in_path} both map to {target}."
            )
        targets[target] = in_path

    return targets, skipped, output_root / "manifest.json"


def _label_path(
    sys_path: Path,
    key: str,
    values: np.ndarray,
) -> Path:
    """Find the unique set and check the label's frame axis before writing."""
    set_dirs = _set_directories(sys_path)
    if not set_dirs:
        raise ValueError(
            f"No set.* directories found in {sys_path} — "
            "is this a valid deepmd/npy system directory?"
        )
    if len(set_dirs) > 1:
        raise NotImplementedError(
            f"Multiple set.* directories found in {sys_path}. "
            "attach_labels currently supports single-set systems only. "
            f"Found: {[d.name for d in set_dirs]}"
        )

    set_dir = set_dirs[0]
    coord_path = set_dir / "coord.npy"
    n_frames = _set_nframes(set_dir)
    if n_frames is None:
        raise ValueError(f"coord.npy not found in {set_dir}. Expected at: {coord_path}")

    if values.ndim not in (1, 2) or not values.shape[-1]:
        raise ValueError(
            f"Expected scalar or vector labels per frame, got {values.shape}."
        )
    if values.shape[0] != n_frames:
        raise ValueError(
            f"values has {values.shape[0]} frames but system "
            f"contains {n_frames} frames (from {coord_path})."
        )

    return set_dir / f"{key}.npy"


def attach_labels(
    data: str | Path,
    head: str | dict,
    values: np.ndarray,
) -> None:
    """Write labels to ``set.*/{key}.npy``, replacing any file of the same name.

    Parameters
    ----------
    data : str | Path
        One deepmd/npy system or a parent directory containing systems.
        Each system must have exactly one ``set.*`` directory.
    head : str | dict
        Label name without the extension or a fitting definition. A dictionary's
        ``property_name`` takes priority and is required for type ``property``.
        Types ``dos``, ``dipole`` and ``polar`` use the type name by default.
    values : np.ndarray
        For a single system, use shape ``(n_frames,)`` or ``(n_frames, dim)``.
        For multiple systems, supply values in sorted directory order, with
        shape ``(n_systems,)`` for one scalar per single-frame system,
        ``(n_systems, n_frames)`` for scalar labels or
        ``(n_systems, n_frames, dim)`` for vectors. Retain the frame axis for
        single-frame vectors.
    """
    directory = Path(data)
    write_labels(directory, label_targets(directory, head, values))


def label_targets(
    data: Path,
    head: str | dict,
    values: np.ndarray,
) -> dict[Path, np.ndarray]:
    """Bind each label array to its destination before opening command outputs."""
    key = label_key(head)
    if not data.is_dir():
        raise ValueError(f"Data path is not a directory: {data}")

    sys_dirs = sorted(
        p for p in data.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    single = any(path.name.startswith("set.") for path in sys_dirs)
    if not single:
        sys_dirs = [
            path
            for path in sys_dirs
            if (path / "type.raw").is_file() or _set_directories(path)
        ]
    if not sys_dirs:
        raise ValueError(
            f"No set.* directories or system subdirectories found in {data}."
        )

    values = np.asarray(values, dtype=np.float64)
    if single:
        arrays = [values]
        sys_dirs = [data]
    elif not values.ndim or len(values) != len(sys_dirs):
        raise ValueError(
            f"Expected {len(sys_dirs)} entries along the first axis for systems "
            f"in {data}, got shape {values.shape}."
        )
    else:
        arrays = [np.atleast_1d(row) for row in values]

    paths = [
        _label_path(folder, key, array)
        for folder, array in zip(sys_dirs, arrays, strict=True)
    ]
    inputs = system_files(map(str, sys_dirs))
    check_output_paths(paths, (path for path in inputs if path.name != f"{key}.npy"))
    return dict(zip(paths, arrays, strict=True))


def write_labels(data: Path, targets: dict[Path, np.ndarray]) -> None:
    """Stage all selected labels before replacing any existing file."""
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        entries = {}
        for index, (path, array) in enumerate(targets.items()):
            if path.exists() and not path.is_file():
                raise ValueError(f"Label destination must be a file: {path}.")
            staged = Path(tmp) / f"{index}.npy"
            np.save(staged, array)
            entries[path] = staged
        publish_dataset(entries, data)
