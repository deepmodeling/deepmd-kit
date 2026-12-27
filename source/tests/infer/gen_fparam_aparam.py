#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate fparam_aparam test models from a pre-committed .pth.

Converts the pre-committed fparam_aparam_default.pth (checked into git) to
portable inference formats. Produces:
  - fparam_aparam_default.pt2: model WITH default_fparam
  - fparam_aparam_default.savedmodel: JAX model WITH default_fparam
  - fparam_aparam.pt2: same weights WITHOUT default_fparam
  - fparam_aparam.pth: same weights WITHOUT default_fparam (torch.jit)
Also prints reference values for C++ tests.
"""

import copy
import json
import os
import sys

import numpy as np

# Ensure the source tree is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from gen_common import (
    ensure_inductor_compiler,
    load_custom_ops,
    write_expected_ref,
)


def main():
    import torch

    from deepmd.jax.utils.serialization import (
        deserialize_to_file as jax_deserialize_to_file,
    )
    from deepmd.pt.model.model import (
        get_model,
    )
    from deepmd.pt.utils.serialization import (
        deserialize_to_file as pt_deserialize_to_file,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file as pt_expt_deserialize_to_file,
    )

    ensure_inductor_compiler()
    load_custom_ops()

    base_dir = os.path.dirname(__file__)

    # ---- 1. Load pre-committed .pth (has type_one_side=False) ----
    pth_default_path = os.path.join(base_dir, "fparam_aparam_default.pth")
    print(f"Loading {pth_default_path} ...")  # noqa: T201
    saved = torch.jit.load(pth_default_path, map_location="cpu")
    config = json.loads(saved.model_def_script)
    # The pre-committed .pth has type_one_side=False, which is incompatible
    # with torch.export. Since this model has only 1 atom type, flipping to
    # type_one_side=True produces identical results (single embedding net).
    config["descriptor"]["type_one_side"] = True
    model = get_model(config)
    model.load_state_dict(saved.state_dict(), strict=False)
    model_dict = model.serialize()

    # ---- 2. Export fparam_aparam_default.pt2 (with default_fparam) ----
    data_default = {
        "model": model_dict,
        "model_def_script": config,
        "backend": "PyTorch",
        "software": "deepmd-kit",
        "version": "3.0.0",
    }
    pt2_default_path = os.path.join(base_dir, "fparam_aparam_default.pt2")
    print(f"Exporting to {pt2_default_path} ...")  # noqa: T201
    pt_expt_deserialize_to_file(
        pt2_default_path, copy.deepcopy(data_default), do_atomic_virial=True
    )

    savedmodel_default_path = os.path.join(base_dir, "fparam_aparam_default.savedmodel")
    print(f"Exporting to {savedmodel_default_path} ...")  # noqa: T201
    jax_deserialize_to_file(savedmodel_default_path, copy.deepcopy(data_default))

    # ---- 3. Export fparam_aparam artifacts (without default_fparam) ----
    config_no_default = copy.deepcopy(config)
    config_no_default["fitting_net"].pop("default_fparam", None)
    model_no_default = get_model(config_no_default)
    model_no_default.load_state_dict(saved.state_dict(), strict=False)
    data_no_default = {
        "model": model_no_default.serialize(),
        "model_def_script": config_no_default,
        "backend": "PyTorch",
        "software": "deepmd-kit",
        "version": "3.0.0",
    }

    pt2_path = os.path.join(base_dir, "fparam_aparam.pt2")
    print(f"Exporting to {pt2_path} ...")  # noqa: T201
    pt_expt_deserialize_to_file(
        pt2_path, copy.deepcopy(data_no_default), do_atomic_virial=True
    )

    savedmodel_path = os.path.join(base_dir, "fparam_aparam.savedmodel")
    print(f"Exporting to {savedmodel_path} ...")  # noqa: T201
    jax_deserialize_to_file(savedmodel_path, copy.deepcopy(data_no_default))

    pth_path = os.path.join(base_dir, "fparam_aparam.pth")
    pth_exported = False
    print(f"Exporting to {pth_path} ...")  # noqa: T201
    try:
        pt_deserialize_to_file(pth_path, copy.deepcopy(data_no_default))
        pth_exported = True
    except RuntimeError as e:
        print(f"WARNING: .pth export failed ({e}), skipping.")  # noqa: T201

    print("Export done.")  # noqa: T201

    # ---- 4. Run inference via DeepPot to get reference values ----
    from deepmd.infer import (
        DeepPot,
    )

    dp = DeepPot(pt2_path)

    coord = np.array(
        [
            12.83,
            2.56,
            2.18,
            12.09,
            2.87,
            2.74,
            0.25,
            3.32,
            1.68,
            3.36,
            3.00,
            1.81,
            3.51,
            2.51,
            2.60,
            4.27,
            3.22,
            1.56,
        ],
        dtype=np.float64,
    )
    atype = [0, 0, 0, 0, 0, 0]
    box = np.array([13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0], dtype=np.float64)
    fparam_val = np.array([0.25852028], dtype=np.float64)
    fparam_override = np.array([0.5], dtype=np.float64)
    aparam_val = np.array([0.25852028] * 6, dtype=np.float64)

    e, f, v, ae, av = dp.eval(
        coord,
        box,
        atype,
        fparam=fparam_val,
        aparam=aparam_val,
        atomic=True,
    )

    # ---- 4a. Write sidecar for fparam_aparam.pt2/.pth tests ----
    # Consumers: api_cc/api_c test_deeppot_universal.cc and
    # api_cc test_deeppot_a_fparam_aparam_nframes_ptexpt.cc
    # Note: test_deeppot_ptexpt.cc also loads fparam_aparam.pt2 but only for
    # JSON-metadata checks; it does not consume these reference values.
    ref_path = os.path.join(base_dir, "fparam_aparam.expected")
    write_expected_ref(
        ref_path,
        sections={
            "default": {
                "expected_e": ae[0, :, 0],
                "expected_f": f[0],
                "expected_v": av[0],
            },
        },
        source_script="source/tests/infer/gen_fparam_aparam.py",
    )
    print(f"Wrote {ref_path}")  # noqa: T201
    print(f"// fparam_aparam total energy: {e[0, 0]:.18e}")  # noqa: T201

    # ---- 4b. Sidecar for default_fparam model (.pt2) ----
    # Consumers: test_deeppot_default_fparam_{pt,ptexpt}.cc
    dp_default = DeepPot(pt2_default_path)
    e_d, f_d, _v_d, ae_d, av_d = dp_default.eval(
        coord,
        box,
        atype,
        fparam=fparam_val,
        aparam=aparam_val,
        atomic=True,
    )
    _e_override, f_override, _v_override, ae_override, av_override = dp_default.eval(
        coord,
        box,
        atype,
        fparam=fparam_override,
        aparam=aparam_val,
        atomic=True,
    )
    ref_path_default = os.path.join(base_dir, "fparam_aparam_default.expected")
    write_expected_ref(
        ref_path_default,
        sections={
            "default": {
                "expected_e": ae_d[0, :, 0],
                "expected_f": f_d[0],
                "expected_v": av_d[0],
            },
            "override": {
                "expected_e": ae_override[0, :, 0],
                "expected_f": f_override[0],
                "expected_v": av_override[0],
            },
        },
        source_script="source/tests/infer/gen_fparam_aparam.py",
    )
    print(f"Wrote {ref_path_default}")  # noqa: T201
    print(f"// default_fparam total energy: {e_d[0, 0]:.18e}")  # noqa: T201

    # ---- 5. Verify .pth gives same results ----
    if pth_exported:
        dp_pth = DeepPot(pth_path)
        e_pth, f_pth, v_pth, ae_pth, av_pth = dp_pth.eval(
            coord,
            box,
            atype,
            fparam=fparam_val,
            aparam=aparam_val,
            atomic=True,
        )
        tol = 1e-10
        e_diff = abs(e[0, 0] - e_pth[0, 0])
        f_diff = np.max(np.abs(f - f_pth))
        v_diff = np.max(np.abs(v - v_pth))
        ae_diff = np.max(np.abs(ae - ae_pth))
        av_diff = np.max(np.abs(av - av_pth))
        print(f"\n// .pth vs .pt2 energy diff: {e_diff:.2e}")  # noqa: T201
        print(f"// .pth vs .pt2 force max diff: {f_diff:.2e}")  # noqa: T201
        print(f"// .pth vs .pt2 virial max diff: {v_diff:.2e}")  # noqa: T201
        print(f"// .pth vs .pt2 atom_energy max diff: {ae_diff:.2e}")  # noqa: T201
        print(f"// .pth vs .pt2 atom_virial max diff: {av_diff:.2e}")  # noqa: T201
        assert e_diff < tol, f"Energy parity failed: diff={e_diff:.2e}"
        assert f_diff < tol, f"Force parity failed: diff={f_diff:.2e}"
        assert v_diff < tol, f"Virial parity failed: diff={v_diff:.2e}"
        assert ae_diff < tol, f"Atom energy parity failed: diff={ae_diff:.2e}"
        assert av_diff < tol, f"Atom virial parity failed: diff={av_diff:.2e}"
    else:
        print("\n// Skipping .pth verification (export failed).")  # noqa: T201

    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
