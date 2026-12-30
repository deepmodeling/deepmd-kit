# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert molecular tables, structure files and frame labels to DeePMD arrays."""

from __future__ import (
    annotations,
)

import glob as _glob
import json
import logging
from pathlib import (
    Path,
)

import numpy as np

from deepmd.data.paths import (
    system_files,
)
from deepmd.files import (
    check_output_paths,
)
from dpa_adapt._validation import (
    label_key,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    _set_nframes,
    read_system,
)
from dpa_adapt.data.smiles import (
    is_molecular_table,
    smiles_to_npy,
)
from dpa_adapt.data.validate import (
    check_data,
)

_LOG = logging.getLogger("dpa_adapt")


def convert(
    input_path: str,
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

    Other inputs are read with dpdata. For a glob, mirror the input tree
    under ``output_dir`` and record each match in ``manifest.json``. Files
    in one directory must have distinct stems because both ``a.xyz`` and
    ``a.sdf`` map to ``a/``. The returned dictionary identifies the method
    and output paths. Each destination system must be empty unless
    ``overwrite=True`` permits replacing its sets and type files.
    """
    is_smiles_fmt = isinstance(fmt, str) and fmt.lower() == "smiles"
    if is_smiles_fmt or (fmt is None and is_molecular_table(input_path, smiles_col)):
        result = smiles_to_npy(
            data=input_path,
            mol_dir=mol_dir,
            output_dir=output_dir,
            property_name=property_name,
            property_col=property_col,
            type_map=type_map,
            train_ratio=train_ratio,
            smiles_col=smiles_col,
            mol_template=mol_template,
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

    input_str = str(input_path)
    if _glob.has_magic(input_str):
        outputs = _batch_convert(
            glob_pattern=input_str,
            output_dir=output_dir,
            fmt=fmt or "auto",
            type_map=type_map,
            validate=validate,
            strict=strict,
            overwrite=overwrite,
        )
        return {
            "method": "batch_dpdata",
            "output_dirs": outputs,
            "manifest": str(Path(output_dir).resolve() / "manifest.json"),
        }

    _check_structure_outputs({Path(output_dir).resolve(): Path(input_path)}, overwrite)
    out = _convert_dpdata(
        input_path=input_path,
        output_dir=output_dir,
        fmt=fmt,
        type_map=type_map,
        validate=validate,
        strict=strict,
    )
    return {"method": "dpdata", "output_dir": out}


def _check_structure_outputs(
    targets: dict[Path, Path], overwrite: bool, manifest: Path | None = None
) -> None:
    """Check every destination before dpdata removes any existing set directories."""
    outputs = list(targets)
    if manifest is not None:
        outputs.append(manifest)
    for folder in targets:
        if not folder.exists():
            continue
        if not folder.is_dir() or (not overwrite and any(folder.iterdir())):
            raise FileExistsError(
                f"Use an empty directory for the output system at {folder}."
            )
        outputs.extend(folder.glob("*.raw"))
    for source in targets.values():
        for path in (source.absolute(), source.resolve()):
            if any(parent in targets for parent in path.parents):
                raise ValueError(f"Cannot replace a system containing input {source}.")
    check_output_paths(outputs, targets.values())
    if manifest is not None and manifest.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest {manifest} exists. Use a fresh output directory."
        )


def _convert_dpdata(
    input_path: str,
    output_dir: str,
    fmt: str | None = None,
    type_map: list[str] | None = None,
    validate: bool = True,
    strict: bool = False,
) -> str:
    """Convert structure files in the requested element order and validate on disk."""
    system = read_system(str(input_path), fmt or "auto", type_map)
    output_dir = str(Path(output_dir).resolve())
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    system.to("deepmd/npy", output_dir)
    if validate:
        loaded = read_system(output_dir, "deepmd/npy")
        for issue in check_data(loaded, strict=strict):
            _LOG.warning("[Validation] %s", issue.description)
    return output_dir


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


def _batch_convert(
    glob_pattern: str,
    output_dir: str,
    fmt: str,
    type_map: list[str] | None = None,
    validate: bool = True,
    strict: bool = False,
    overwrite: bool = False,
) -> list[str]:
    """
    Convert every file matching a glob pattern to deepmd/npy in one call.

    The input directory tree is mirrored under ``output_dir``: a match at
    ``<base>/sub/run/OUTCAR`` (where ``<base>`` is the non-wildcard prefix of
    ``glob_pattern``) is written to ``<output_dir>/sub/run/OUTCAR/``. Files
    in one directory must have distinct stems. For example, ``a.xyz`` and
    ``a.sdf`` both map to ``a/``.

    A ``manifest.json`` recording inputs, outputs, and skipped files is
    written into ``output_dir``.

    Parameters
    ----------
    glob_pattern : str
        Glob pattern for the input files, e.g. ``"./calcs/**/OUTCAR"``.
    output_dir : str
        Root directory for the mirrored deepmd/npy output tree.
    fmt : str
        dpdata format string, applied to every match.
    type_map : list[str], optional
        Ordered element symbol list, passed through to ``convert()``.
    validate : bool
        Passed through to the dpdata converter.
    strict : bool
        If True, the first failure (a conversion error or, when ``validate``
        is on, a validation issue) raises instead of being skipped. If False
        (default), failures are logged and skipped, and conversion continues.
    overwrite : bool
        Allow replacement of existing system sets, type files and the manifest.

    Returns
    -------
    list[str]
        Resolved paths of the successfully created deepmd/npy directories,
        in sorted input order. Feeds directly into ``load_data()``.
    """
    output_root = Path(output_dir).resolve()
    base = _glob_base(glob_pattern)
    matches = sorted(_glob.glob(glob_pattern, recursive=True))
    if not matches:
        raise FileNotFoundError(f"No files matched pattern: {glob_pattern}")

    converted: list[dict] = []
    skipped: list[dict] = []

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
        target = (output_root / rel.parent / in_path.stem).resolve()
        if target in targets:
            raise ValueError(
                f"Inputs {targets[target]} and {in_path} both map to {target}."
            )
        targets[target] = in_path

    manifest_path = output_root / "manifest.json"
    _check_structure_outputs(targets, overwrite, manifest_path)
    output_root.mkdir(parents=True, exist_ok=True)
    for out_sub, in_path in targets.items():
        try:
            out = _convert_dpdata(
                input_path=str(in_path),
                output_dir=str(out_sub),
                fmt=fmt,
                type_map=type_map,
                validate=validate,
                strict=strict,
            )
            converted.append({"input": str(in_path), "output": out})
        except (DPADataError, OSError, ValueError) as e:
            if strict:
                raise
            _LOG.warning("[convert] skipping %s: %s", in_path, e)
            skipped.append({"input": str(in_path), "error": str(e)})

    manifest = {
        "glob_pattern": glob_pattern,
        "fmt": fmt,
        "type_map": type_map,
        "converted": converted,
        "skipped": skipped,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    _LOG.info(
        "[convert] %d converted, %d skipped — manifest: %s",
        len(converted),
        len(skipped),
        manifest_path,
    )

    return [c["output"] for c in converted]


def _label_path(
    sys_path: Path,
    key: str,
    values: np.ndarray,
) -> Path:
    """Find the unique set and check the label's frame axis before writing."""
    set_dirs = sorted(p for p in sys_path.glob("set.*") if p.is_dir())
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
    key = label_key(head)
    data = Path(data)
    if not data.is_dir():
        raise ValueError(f"Data path is not a directory: {data}")

    sys_dirs = sorted(
        p for p in data.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not sys_dirs:
        raise ValueError(
            f"No set.* directories or system subdirectories found in {data}."
        )

    values = np.asarray(values, dtype=np.float64)
    if any(path.name.startswith("set.") for path in sys_dirs):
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
    for path, array in zip(paths, arrays, strict=True):
        np.save(path, array)
