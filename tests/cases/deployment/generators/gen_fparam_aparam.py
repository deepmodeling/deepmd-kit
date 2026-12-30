#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export parameterized potentials with and without a default frame parameter."""

import os

import numpy as np

from ...data.water import (
    six_atom_inputs,
)
from ...paths import (
    DEPLOYMENT_INPUTS,
    model_dir,
)
from .gen_common import (
    check_reference,
    export_yaml,
    prepare_runtime,
    write_expected_ref,
)


def main() -> None:
    prepare_runtime()

    from deepmd.infer import (
        DeepPot,
    )

    base_dir = model_dir(create=True)
    pt2_path = os.path.join(base_dir, "fparam_aparam.pt2")
    pt2_default_path = os.path.join(base_dir, "fparam_aparam_default.pt2")
    export_yaml(str(DEPLOYMENT_INPUTS / "fparam_aparam.yaml"), pt2_path)
    export_yaml(str(DEPLOYMENT_INPUTS / "fparam_aparam_default.yaml"), pt2_default_path)

    dp = DeepPot(pt2_path)

    coord, box, _ = six_atom_inputs()
    atype = [0] * 6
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

    check_reference(
        "fparam_aparam",
        "default",
        energy=e,
        force=f,
        virial=v,
        atomic_energy=ae,
        atomic_virial=av,
    )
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
        source_script=__file__,
    )
    print(f"Wrote {ref_path}")  # noqa: T201
    print(f"// fparam_aparam total energy: {e[0, 0]:.18e}")  # noqa: T201

    dp_default = DeepPot(pt2_default_path)
    e_d, f_d, v_d, ae_d, av_d = dp_default.eval(
        coord,
        box,
        atype,
        aparam=aparam_val,
        atomic=True,
    )
    for actual, expected in zip(
        (e_d, f_d, v_d, ae_d, av_d), (e, f, v, ae, av), strict=True
    ):
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=1e-10, equal_nan=False
        )
    e_override, f_override, _v_override, ae_override, av_override = dp_default.eval(
        coord,
        box,
        atype,
        fparam=fparam_override,
        aparam=aparam_val,
        atomic=True,
    )
    assert not np.allclose(e_d, e_override)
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
        source_script=__file__,
    )
    print(f"Wrote {ref_path_default}")  # noqa: T201
    print(f"// default_fparam total energy: {e_d[0, 0]:.18e}")  # noqa: T201


if __name__ == "__main__":
    main()
