#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export parameterized potentials with and without a default frame parameter."""

import copy

import numpy as np

from ...data.water import (
    oxygen_inputs,
)
from ...paths import (
    DEPLOYMENT_INPUTS,
    model_dir,
)
from ..expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)
from .gen_common import (
    prepare_runtime,
)


def _with_default(data: dict, fparam: np.ndarray) -> dict:
    """Supply the same default to the stored weights and the model definition."""
    record = copy.deepcopy(data)
    fitting = record["model"]["fitting"]
    fitting["default_fparam"] = fparam.tolist()
    fitting["@variables"]["default_fparam_tensor"] = fparam.copy()
    record["model_def_script"]["fitting_net"]["default_fparam"] = fparam.tolist()
    return record


def main() -> None:
    prepare_runtime()

    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    directory = model_dir(create=True)
    archive = directory / "fparam_aparam.pt2"
    default_archive = directory / "fparam_aparam_default.pt2"
    coord, box, atype, fparam, aparam = oxygen_inputs()
    source = load_dp_model(str(DEPLOYMENT_INPUTS / "fparam_aparam.yaml"))
    conditioned = _with_default(source, fparam)
    deserialize_to_file(str(archive), source, do_atomic_virial=True)
    deserialize_to_file(str(default_archive), conditioned, do_atomic_virial=True)

    with DeepPot(str(archive)) as dp:
        explicit = dp.eval(coord, box, atype, fparam=fparam, aparam=aparam, atomic=True)
    e, f, v, ae, av = explicit
    check_reference(
        "fparam_aparam",
        "default",
        energy=e,
        force=f,
        virial=v,
        atomic_energy=ae,
        atomic_virial=av,
    )
    with DeepPot(str(default_archive)) as dp:
        default = dp.eval(coord, box, atype, aparam=aparam, atomic=True)
        override = dp.eval(
            coord, box, atype, fparam=np.array([0.5]), aparam=aparam, atomic=True
        )
    for actual, expected in zip(default, explicit, strict=True):
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=1e-10, equal_nan=False
        )
    assert not np.allclose(default[0], override[0])
    sections = {
        name: atomic_reference(ae, f, av)
        for name, (_, f, _, ae, av) in (("default", default), ("override", override))
    }
    write_expected_ref(default_archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
