#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export a DPA3 model with default and explicit charge-spin conditions."""

import numpy as np

from tests.cases.data.water import (
    six_atom_inputs,
)
from tests.cases.model_inputs.dpa3 import (
    deployment_config,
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


def main() -> None:
    config = deployment_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])

    from deepmd.deploy import (
        freeze,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.infer import (
        open_session,
    )

    archive = model_dir(create=True) / "chg_spin.pt2"
    artifact = freeze(build(config), archive)
    assert artifact.info.default_values["charge_spin"] == (0.0, 1.0)
    coord, box, atype = six_atom_inputs()
    sections = {}
    explicit = np.array([[1.0, 2.0]], dtype=np.float64)
    with open_session(archive) as session:
        for prefix, cell in (("", box), ("nopbc_", None)):
            for label, conditions in (
                ("default", {}),
                ("explicit", {"charge_spin": explicit}),
            ):
                section = prefix + label
                values = predict(session, coord, cell, atype, **conditions)
                check_reference(
                    "chg_spin",
                    section,
                    energy=values["energy"],
                    force=values["force"],
                    virial=values["virial"],
                )
                sections[section] = atomic_reference(values)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
