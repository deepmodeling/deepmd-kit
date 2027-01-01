# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common utilities shared by model generation scripts (gen_*.py)."""

import copy
import json
import os
import zipfile
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from ...data.water import (
    six_atom_inputs,
)
from ..expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)


def model_record(config: dict, *, jitter_seed: int | None = None) -> dict:
    """Serialize a model with its original definition for export."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    definition = copy.deepcopy(config)
    weights = get_model(definition).serialize()
    if jitter_seed is not None:
        from ...models.dpa4 import (
            jitter_zero_arrays,
        )

        # Only the learned child has residual projections. The analytical
        # interaction and the combination layer retain their original biases.
        rng = np.random.default_rng(jitter_seed)
        if definition.get("bridging_method"):
            weights["models"][0] = jitter_zero_arrays(weights["models"][0], rng)
        else:
            weights = jitter_zero_arrays(weights, rng)
    return {"model": weights, "model_def_script": definition}


def write_dpa_reference(archive: str, model: str, source_script: str) -> None:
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
            sections[section] = atomic_reference(ae, f, av)

    write_expected_ref(
        Path(archive).with_suffix(".expected"),
        sections,
        source_script=source_script,
    )


def read_weights(source: Path) -> dict:
    """Read the fixed weights and model definition of a deployment test."""
    from deepmd.execution.programs.archive import (
        decode_model_record,
    )

    return decode_model_record(source.read_bytes())


def export_fixture(source: Path, target: str) -> None:
    """Export the test weights with per-atom virial support."""
    from deepmd.export.serialization import (
        export_model_record,
    )

    export_model_record(target, read_weights(source), do_atomic_virial=True)


def archive_entries(path: str | Path) -> tuple[dict, set[str]]:
    """Read the metadata and entry names for independent archive layout checks."""
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        return metadata, set(archive.namelist())


def rewrite_entries(
    source: str | Path,
    target: str | Path,
    replacements: dict[str, Callable[[bytes], bytes]],
) -> None:
    """Copy the archive one entry at a time, replacing only the named records."""
    with zipfile.ZipFile(source) as original:
        absent = replacements.keys() - set(original.namelist())
        if absent:
            raise RuntimeError(f"{source} does not contain {sorted(absent)}")
        with zipfile.ZipFile(target, "w") as result:
            for entry in original.infolist():
                blob = original.read(entry)
                if entry.filename in replacements:
                    blob = replacements[entry.filename](blob)
                result.writestr(entry, blob)


def derive_pair_exclude_pt2(
    src_pt2: str | Path, dst_pt2: str | Path, exclude_types: list[list[int]]
) -> None:
    """Update graph masks in the three model records and preserve compiled programs."""

    def update(data: bytes, *, nested: bool = False) -> bytes:
        record = json.loads(data)
        model = record["model"] if nested else record
        model["pair_exclude_types"] = exclude_types
        return json.dumps(record).encode()

    rewrite_entries(
        src_pt2,
        dst_pt2,
        {
            "model/extra/metadata.json": update,
            "model/extra/model.json": lambda data: update(data, nested=True),
            "model/extra/model_def_script.json": update,
        },
    )


def check_baseline(
    src_pt2: str | Path, model_data: dict, *, bounded_neighbors: bool
) -> None:
    """Check the graph layout, atomic virials and weights before deriving a model."""
    from deepmd.export.serialization import (
        serialize_from_file,
    )

    source = serialize_from_file(str(src_pt2))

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


def under_lsan() -> bool:
    """Detect standalone sanitizer runs before compiler setup clears LD_PRELOAD."""
    return (
        os.environ.get("DP_GEN_UNDER_SANITIZER") == "lsan"
        or "lsan" in os.environ.get("LD_PRELOAD", "").lower()
    )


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
