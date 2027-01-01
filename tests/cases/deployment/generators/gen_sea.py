#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the water model with and without atomic virials for native inference."""

from ...paths import (
    DEPLOYMENT_EXPECTED,
    DEPLOYMENT_INPUTS,
    model_dir,
)
from ...reference.weights import (
    read_weights,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    source_model,
)


def main() -> None:
    from deepmd import (
        deploy,
        execution,
    )
    from deepmd.device import (
        resolve_device,
    )

    from ..case import (
        Case,
    )

    directory = model_dir(create=True)
    data = read_weights(DEPLOYMENT_INPUTS / "deeppot_sea.json")
    model = source_model(data)
    deploy.freeze(model, directory / "deeppot_sea.pt2")
    request = execution.Request(outputs=("energy", "force", "virial", "atom_energy"))
    deploy.freeze(
        model,
        directory / "deeppot_sea_no_atomic_virial.pt2",
        entries=((request, execution.Target(resolve_device())),),
    )

    # The masked driver excludes the coincident pair in the MPI deviation test.
    data["model"]["pair_exclude_types"] = [[0, 0]]
    data["model_def_script"]["pair_exclude_types"] = [[0, 0]]
    deploy.freeze(source_model(data), directory / "deeppot_sea_pairexcl.pt2")

    # The independent predictions retain the precision of the reference data.
    case = Case(DEPLOYMENT_EXPECTED / "deeppot-testcase.json")
    periodic, isolated, _ = case.results
    sections = {
        name: {
            "expected_e": frame.atomic_energy,
            "expected_f": frame.force,
            "expected_v": frame.atomic_virial,
        }
        for name, frame in (("pbc", periodic), ("nopbc", isolated))
    }
    write_expected_ref(directory / "deeppot_sea.expected", sections, __file__)


if __name__ == "__main__":
    main()
