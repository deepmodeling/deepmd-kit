# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common utilities shared by model generation scripts (gen_*.py)."""

import glob
import json
import os
import shutil
import sys
import zipfile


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
    and subsequent backend conversions all see the same exclusion. This avoids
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
    import numpy as np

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


def ensure_inductor_compiler():
    """Ensure torch._inductor can find a C++ compiler.

    Honours the ``CXX`` environment variable (standard CMake / CI convention).
    Falls back to torch._inductor's built-in default if ``CXX`` is not set.
    Also clears ``LD_PRELOAD`` so compiler subprocesses don't inherit the LSAN
    runtime, which causes false leak reports and non-zero exit codes in g++.
    """
    cxx = os.environ.get("CXX")
    if cxx:
        import torch._inductor.config as inductor_config

        inductor_config.cpp.cxx = (cxx,)
    os.environ.pop("LD_PRELOAD", None)


def load_custom_ops():
    """Load custom op library if not already registered.

    Normally ``import deepmd.pt`` loads the library from SHARED_LIB_DIR
    (via ``cxx_op.py``).  This function is a fallback for running gen
    scripts in environments where the .so hasn't been installed there
    (e.g. standalone development).  It searches build directories for
    ``libdeepmd_op_pt.so`` and loads the first one found.

    Must be called AFTER importing deepmd.pt to avoid double-registration.
    """
    import torch

    if hasattr(torch.ops, "deepmd") and hasattr(torch.ops.deepmd, "border_op"):
        return
    # Search common build directory locations relative to this file
    search_base = os.path.realpath(os.path.dirname(__file__))
    candidates = glob.glob(
        os.path.join(
            search_base, "..", "..", "..", "build*", "op", "pt", "libdeepmd_op_pt.so"
        )
    ) + glob.glob(
        os.path.join(
            search_base, "..", "..", "build*", "op", "pt", "libdeepmd_op_pt.so"
        )
    )
    for lib in candidates:
        try:
            torch.ops.load_library(lib)
        except Exception as e:
            print(f"NOTE: custom op library not loaded ({e})", file=sys.stderr)  # noqa: T201
        break


def print_cpp_values(label, ae, f, av):
    """Print C++ reference arrays for energy, force, and virial.

    Debug helper. Production gen scripts should write sidecar reference files
    via ``write_expected_ref`` instead; this is kept for ad-hoc inspection
    when porting models or comparing pt/pt_expt outputs by hand.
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
    import numpy as np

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
