# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common utilities shared by model generation scripts (gen_*.py)."""

import copy
import json
import os
import shutil
import zipfile
from functools import (
    cache,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import yaml

from ..water import (
    BOX,
    COORD,
    TYPE_OH,
)


def model_record(config: dict) -> dict:
    """Build NumPy weights while preserving the model definition for export."""
    from deepmd.dpmodel.model import (
        get_model,
    )

    model = get_model(copy.deepcopy(config))
    return {"model": model.serialize(), "model_def_script": config}


def six_atom_inputs() -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return the six-atom coordinates, periodic cell and binary type indices."""
    # The host uses lower and upper box limits and one-based atom types.
    lengths = BOX[1:6:2] - BOX[:6:2]
    cell = np.diag(lengths).astype(np.float64)
    return COORD.flatten(), cell.ravel(), (TYPE_OH - 1).tolist()


def six_atom_spins() -> np.ndarray:
    """Return the moments on the two magnetic sites of the six-atom system."""
    spin = np.zeros((6, 3), dtype=np.float64)
    spin[0] = [0.13, 0.02, 0.03]
    spin[3] = [0.14, 0.10, 0.12]
    return spin.ravel()


@cache
def _inference_reference() -> dict:
    """Read independent predictions for the fixed native test systems."""
    with Path(__file__).with_name("inference_reference.yaml").open() as stream:
        return yaml.safe_load(stream)


def check_reference(model: str, section: str, **outputs: np.ndarray) -> None:
    """Validate the exported model before recording native reference arrays."""
    reference = _inference_reference()[model][section]
    assert outputs.keys() == reference.keys()
    for key, values in outputs.items():
        np.testing.assert_allclose(
            values.ravel(),
            reference[key],
            rtol=0,
            atol=1e-10,
            equal_nan=False,
            err_msg=f"{model} {section} {key}",
        )


def write_dpa_reference(archive: str, model: str) -> None:
    """Check the DPA export and save its per-atom decomposition for C++."""
    from deepmd.infer import (
        DeepPot,
    )

    coord, box, atype = six_atom_inputs()
    sections = {}
    with DeepPot(archive) as potential:
        for section, cell in (("pbc", box), ("nopbc", None)):
            e, f, v, ae, av = potential.eval(coord, cell, atype, atomic=True)
            check_reference(model, section, energy=e, force=f, virial=v)
            sections[section] = {
                "expected_e": ae[0, :, 0],
                "expected_f": f[0],
                "expected_v": av[0],
            }

    write_expected_ref(
        Path(archive).with_suffix(".expected"),
        sections,
        source_script=f"tests/cases/infer/gen_{model}.py",
    )


def export_yaml(source: str, target: str) -> None:
    """Export the committed portable weights with per-atom virial support."""
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    deserialize_to_file(target, load_dp_model(source), do_atomic_virial=True)


def derive_pair_exclude_pt2(
    src_pt2: str, dst_pt2: str, exclude_types: list[list[int]]
) -> None:
    """Derive a model-level ``pair_exclude_types`` variant of a ``.pt2`` archive.

    Parameters
    ----------
    src_pt2 : str
        Path to the no-exclusion baseline ``.pt2``. Must have the same weights
        and neighborhood selection as the desired variant.
    dst_pt2 : str
        Path to write the derived ``.pt2``.
    exclude_types : list[list[int]]
        The ``pair_exclude_types`` list to inject, e.g. ``[[0, 1]]``.

    Notes
    -----
    Both C++ and Python apply model-level pair exclusions while building
    the graph. Only the metadata, the serialized model and the training
    configuration depend on the exclusion list. The compiled program and
    any nested communication program consume the resulting masked edges.
    """
    with zipfile.ZipFile(src_pt2) as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(dst_pt2, "w") as zout:
        for info, blob in entries:
            if info.filename == "model/extra/metadata.json":
                meta = json.loads(blob)
                meta["pair_exclude_types"] = exclude_types
                blob = json.dumps(meta).encode()
            elif info.filename == "model/extra/model.json":
                mdl = json.loads(blob)
                mdl["model"]["pair_exclude_types"] = exclude_types
                blob = json.dumps(mdl).encode()
            elif info.filename == "model/extra/model_def_script.json":
                config = json.loads(blob)
                config["pair_exclude_types"] = exclude_types
                blob = json.dumps(config).encode()
            zout.writestr(info, blob)


def reuse_pt2(
    src_pt2: str, dst_pt2: str, model_data: dict, *, bounded_neighbors: bool
) -> None:
    """Reuse an explicitly selected fixture after checking its complete model.

    Check the graph layout, neighbor selection, atomic virials and every
    serialized weight before copying an archive from the same run.
    Creation timestamps may differ between equivalent source records.
    """
    from deepmd.export.serialization import (
        serialize_from_file,
    )

    source = serialize_from_file(src_pt2)

    def equal(left: Any, right: Any) -> bool:
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return (
                isinstance(left, np.ndarray)
                and isinstance(right, np.ndarray)
                and left.dtype == right.dtype
                and np.array_equal(left, right)
            )
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(
                equal(left[key], right[key]) for key in left
            )
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                equal(a, b) for a, b in zip(left, right, strict=True)
            )
        return left == right

    if (
        source["lower_input_kind"] != "graph"
        or source["bounded_neighbors"] is not bounded_neighbors
        or not source["do_atomic_virial"]
    ):
        raise ValueError(f"Incompatible lower/atomic-virial contract in {src_pt2}")
    if not equal(source["model"], model_data["model"]):
        raise ValueError(f"Model architecture or weights differ from {src_pt2}")
    shutil.copyfile(src_pt2, dst_pt2)


def model_dir() -> Path:
    """Return the build-owned directory for model archives and reference sidecars."""
    directory = Path(os.environ["DEEPMD_TEST_MODEL_DIR"]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def prepare_runtime() -> None:
    """Load the selected SDK operators before importing the export runtime."""
    import torch

    library = os.environ.get("DEEPMD_TEST_OP_LIBRARY")
    if library:
        path = Path(library).resolve(strict=True)
        if str(path) not in torch.ops.loaded_libraries:
            if hasattr(torch.ops.deepmd, "enable_mpi"):
                raise RuntimeError(
                    f"PyTorch operators already registered before loading {path}"
                )
            torch.ops.load_library(str(path))

    # Compiler processes must not inherit the LeakSanitizer runtime.
    os.environ.pop("LD_PRELOAD", None)
    cxx = os.environ.get("CXX")
    if cxx:
        import torch._inductor.config as inductor_config

        inductor_config.cpp.cxx = (cxx,)


def write_expected_ref(
    path: str | Path,
    sections: dict[str, dict[str, np.ndarray]],
    source_script: str | None = None,
) -> None:
    """Write a plain-text sidecar reference file for C++ tests.

    Parameters
    ----------
    path : str
        Output file path.
    sections : dict[str, dict[str, np.ndarray]]
        Mapping ``case_name -> {array_name: 1-D or flattenable array}``.
    source_script : str, optional
        Name of the gen script for the header comment.

    Notes
    -----
    File layout::

        # auto-generated by <source_script> -- do not edit
        [pbc]
        expected_e 6
        5.386638169248214592e-02
        ...
        expected_f 18
        ...

        [nopbc]
        ...
    """
    lines = []
    if source_script:
        lines.append(f"# auto-generated by {source_script} -- do not edit")
    else:
        lines.append("# auto-generated -- do not edit")
    for case_name, arrays in sections.items():
        lines.append(f"[{case_name}]")
        for key, arr in arrays.items():
            flat = np.asarray(arr).reshape(-1)
            lines.append(f"{key} {flat.size}")
            for v in flat:
                lines.append(f"{float(v):.18e}")
        lines.append("")  # blank line between sections
    with open(path, "w") as fp:
        fp.write("\n".join(lines).rstrip() + "\n")
