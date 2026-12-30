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

import numpy as np
import yaml


def model_record(config: dict) -> dict:
    """Build NumPy weights while preserving the model definition for export."""
    from deepmd.dpmodel.model.model import (
        get_model,
    )

    model = get_model(copy.deepcopy(config))
    return {"model": model.serialize(), "model_def_script": config}


def six_atom_inputs() -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return the six-atom coordinates, periodic cell and binary type indices."""
    coord = np.array(
        [
            [12.83, 2.56, 2.18],
            [12.09, 2.87, 2.74],
            [0.25, 3.32, 1.68],
            [3.36, 3.00, 1.81],
            [3.51, 2.51, 2.60],
            [4.27, 3.22, 1.56],
        ],
        dtype=np.float64,
    )
    return coord.ravel(), (np.eye(3) * 13.0).ravel(), [0, 1, 1, 0, 1, 1]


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
    """Check the dense DPA export and save its per-atom decomposition for C++."""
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
        source_script=f"source/tests/infer/gen_{model}.py",
    )


def export_yaml(source: str, target: str) -> None:
    """Export the committed portable weights with per-atom virial support."""
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    deserialize_to_file(target, load_dp_model(source), do_atomic_virial=True)


def derive_pair_exclude_pt2(src_pt2, dst_pt2, exclude_types):
    """Derive a model-level ``pair_exclude_types`` variant of a ``.pt2`` archive.

    Parameters
    ----------
    src_pt2 : str
        Path to the no-exclusion baseline ``.pt2``. Must have the same weights
        and ``lower_kind`` as the desired variant (only the exclusion list may
        differ); a graph-lower baseline cannot derive an nlist-lower variant.
    dst_pt2 : str
        Path to write the derived ``.pt2``.
    exclude_types : list[list[int]]
        The ``pair_exclude_types`` list to inject, e.g. ``[[0, 1]]``.

    Notes
    -----
    Model-level ``pair_exclude_types`` is a build-time transform (decision
    #18/A4) applied at the C++ ingestion seam (from ``metadata.json``) and the
    Python DeepEval build seam (from the serialized ``model.json``); it is not
    baked into the exported graph, so the compiled AOTI artifact (including any
    nested with-comm ``.pt2``) is byte-identical to the baseline. Patch metadata,
    the serialized model, and the optional training config so C++, Python,
    and subsequent exports all see the same exclusion. This avoids
    a second inductor compile and is bit-identical to a full recompile.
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


def reuse_pt2(src_pt2, dst_pt2, model_data, *, lower_kind="nlist"):
    """Reuse an explicitly selected fixture after checking its complete model.

    The caller must name an archive generated earlier in this run. This is not
    an existence-based cache: standalone generators still compile afresh.
    Check weights, architecture, precision, lower ABI, and atomic-virial
    support before copying, so later fixture changes cannot silently reuse an
    incompatible model. Ignore provenance such as creation timestamps.
    """
    from deepmd.pt_expt.export.serialization import (
        serialize_from_file,
    )

    source = serialize_from_file(src_pt2)

    def equal(left, right):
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

    if source["lower_input_kind"] != lower_kind or not source["do_atomic_virial"]:
        raise ValueError(f"Incompatible lower/atomic-virial contract in {src_pt2}")
    if not equal(source["model"], model_data["model"]):
        raise ValueError(f"Model architecture or weights differ from {src_pt2}")
    shutil.copyfile(src_pt2, dst_pt2)


def _standalone_op() -> Path | None:
    """Select the active build directory or the only distinct local build."""
    root = Path(__file__).resolve().parents[3]
    library = Path("op/pt/libdeepmd_op_pt.so")
    # The SDK uses a build directory at either source root. Python wheels
    # use a separate build/{wheel_tag} directory for each interpreter ABI.
    candidates = {
        path.resolve()
        for build in ("build*", "source/build*", "build/*")
        for path in root.glob(f"{build}/{library}")
        if path.is_file()
    }
    active = (Path.cwd() / library).resolve()
    if active in candidates:
        return active
    if active.is_file():
        raise RuntimeError(
            f"The active PyTorch operator is outside this build: {active}"
        )
    if len(candidates) > 1:
        raise RuntimeError(
            "Multiple PyTorch operator libraries found. Run the generator from "
            f"the intended build directory: {', '.join(map(str, sorted(candidates)))}"
        )
    return next(iter(candidates), None)


def prepare_runtime() -> None:
    """Load the native operators and configure the compiler before model export."""
    import torch

    from deepmd.pt_expt.runtime.cxx_op import (
        ENABLE_CUSTOMIZED_OP,
    )

    # Standalone builds register enable_mpi even without MPI support.
    if not ENABLE_CUSTOMIZED_OP and not hasattr(torch.ops.deepmd, "enable_mpi"):
        library = _standalone_op()
        if library is not None:
            torch.ops.load_library(str(library))

    # Compiler processes must not inherit the LeakSanitizer runtime.
    os.environ.pop("LD_PRELOAD", None)
    cxx = os.environ.get("CXX")
    if cxx:
        import torch._inductor.config as inductor_config

        inductor_config.cpp.cxx = (cxx,)


def print_cpp_values(label, ae, f, av):
    """Print C++ reference arrays for energy, force, and virial.

    Debug helper. Production gen scripts should write sidecar reference files
    via ``write_expected_ref`` instead; this is kept for ad-hoc inspection
    when checking Python and native inference outputs by hand.
    """
    print(f"\n// ---- {label} ----")  # noqa: T201
    atom_energy = ae[0, :, 0]
    print("  std::vector<VALUETYPE> expected_e = {")  # noqa: T201
    for ii, e in enumerate(atom_energy):
        comma = "," if ii < len(atom_energy) - 1 else ""
        print(f"      {e:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201

    print("  std::vector<VALUETYPE> expected_f = {")  # noqa: T201
    force_flat = f[0].flatten()
    for ii, fv in enumerate(force_flat):
        comma = "," if ii < len(force_flat) - 1 else ""
        print(f"      {fv:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201

    print("  std::vector<VALUETYPE> expected_v = {")  # noqa: T201
    virial_flat = av[0].flatten()
    for ii, v in enumerate(virial_flat):
        comma = "," if ii < len(virial_flat) - 1 else ""
        print(f"      {v:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201


def print_cpp_spin_values(label, ae, f, fm, tot_v, av):
    """Print C++ reference arrays for spin models.

    Debug helper, see ``print_cpp_values``.
    """
    print(f"\n// ---- {label} ----")  # noqa: T201
    atom_energy = ae[0, :, 0]
    print("  std::vector<VALUETYPE> expected_e = {")  # noqa: T201
    for ii, e in enumerate(atom_energy):
        comma = "," if ii < len(atom_energy) - 1 else ""
        print(f"      {e:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201

    print("  std::vector<VALUETYPE> expected_f = {")  # noqa: T201
    force_flat = f[0].flatten()
    for ii, fv in enumerate(force_flat):
        comma = "," if ii < len(force_flat) - 1 else ""
        print(f"      {fv:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201

    print("  std::vector<VALUETYPE> expected_fm = {")  # noqa: T201
    fm_flat = fm[0].flatten()
    for ii, fv in enumerate(fm_flat):
        comma = "," if ii < len(fm_flat) - 1 else ""
        print(f"      {fv:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201

    print("  std::vector<VALUETYPE> expected_tot_v = {")  # noqa: T201
    tot_v_flat = tot_v[0].flatten()
    for ii, v in enumerate(tot_v_flat):
        comma = "," if ii < len(tot_v_flat) - 1 else ""
        print(f"      {v:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201

    print("  std::vector<VALUETYPE> expected_atom_v = {")  # noqa: T201
    av_flat = av[0].flatten()
    for ii, v in enumerate(av_flat):
        comma = "," if ii < len(av_flat) - 1 else ""
        print(f"      {v:.18e}{comma}")  # noqa: T201
    print("  };")  # noqa: T201


def write_expected_ref(path, sections, source_script=None):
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
