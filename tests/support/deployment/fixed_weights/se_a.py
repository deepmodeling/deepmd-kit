#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the water model with and without atomic virials for native inference."""

from tests.cases.data.paths import (
    INFERENCE,
)
from tests.cases.reference.inference.weights import (
    read_weights,
)
from tests.support.deployment.artifacts.expected import (
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.source import (
    source_model,
)


def main() -> None:
    from deepmd import (
        deploy,
        execution,
    )
    from deepmd.tensors.device import (
        resolve_device,
    )
    from tests.cases.reference.inference.values import (
        Case,
    )

    directory = model_dir(create=True)
    data = read_weights(INFERENCE / "deeppot_sea.json")
    model = source_model(data)
    deploy.freeze(model, directory / "deeppot_sea.pt2")
    request = execution.Request(outputs=("energy", "force", "virial", "atom_energy"))
    # Each oxygen in the water fixture has at most one oxygen neighbor.
    # Scaling both statistics preserves the vacant second column and halves
    # the raw environment contribution when a caller occupies that column.
    mean, scale = model.get_descriptor().get_stat_mean_and_stddev()
    mean[0, 1] *= 2
    scale[0, 1] *= 2
    device = resolve_device()
    deploy.freeze(
        model,
        directory / "deeppot_sea_no_atomic_virial.pt2",
        entries=(
            (request, execution.Target(device)),
            (request, execution.Target(device, "selected")),
        ),
    )

    # The masked driver excludes the coincident pair in the MPI deviation test.
    data["model"]["pair_exclude_types"] = [[0, 0]]
    data["model_def_script"]["pair_exclude_types"] = [[0, 0]]
    deploy.freeze(source_model(data), directory / "deeppot_sea_pairexcl.pt2")

    # The independent predictions retain the precision of the reference data.
    case = Case("se_e2_a")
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
