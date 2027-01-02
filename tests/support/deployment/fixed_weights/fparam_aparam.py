#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export parameterized potentials with and without a default frame parameter."""

import copy

import numpy as np

from tests.cases.data.paths import (
    INFERENCE,
)
from tests.cases.data.water import (
    oxygen_inputs,
)
from tests.cases.reference.inference.weights import (
    read_weights,
)
from tests.support.deployment.artifacts.expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    source_model,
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
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.infer import (
        open_session,
    )

    directory = model_dir(create=True)
    archive = directory / "fparam_aparam.pt2"
    default_archive = directory / "fparam_aparam_default.pt2"
    coord, box, atype, fparam, aparam = oxygen_inputs()
    source = read_weights(INFERENCE / "fparam_aparam.json")
    conditioned = _with_default(source, fparam)
    # The TTM fixtures interpret the atomic input as thermal energy or temperature.
    freeze(source_model(source), archive, aparam_units=("eV",))
    freeze(source_model(conditioned), default_archive, aparam_units=("K",))

    with open_session(archive) as session:
        explicit = predict(session, coord, box, atype, fparam=fparam, aparam=aparam)
    check_reference(
        "fparam_aparam",
        "default",
        energy=explicit["energy"],
        force=explicit["force"],
        virial=explicit["virial"],
        atomic_energy=explicit["atom_energy"],
        atomic_virial=explicit["atom_virial"],
    )
    with open_session(default_archive) as session:
        default = predict(session, coord, box, atype, aparam=aparam)
        override = predict(
            session, coord, box, atype, fparam=np.array([0.5]), aparam=aparam
        )
    for name, value in explicit.items():
        np.testing.assert_allclose(
            default[name], value, rtol=0, atol=1e-10, equal_nan=False
        )
    assert not np.allclose(default["energy"], override["energy"])
    sections = {
        "default": atomic_reference(default),
        "override": atomic_reference(override),
    }
    write_expected_ref(default_archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
