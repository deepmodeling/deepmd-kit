#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the water model with and without atomic virials for native inference."""

from ...paths import (
    DEPLOYMENT_EXPECTED,
    DEPLOYMENT_INPUTS,
    model_dir,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    prepare_runtime,
    read_weights,
)


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        export_model_record,
    )

    from ..case import (
        Case,
    )

    directory = model_dir(create=True)
    data = read_weights(DEPLOYMENT_INPUTS / "deeppot_sea.json")
    # The traced derivatives and output signature depend on the request.
    for name, atomic in (
        ("deeppot_sea.pt2", True),
        ("deeppot_sea_no_atomic_virial.pt2", False),
    ):
        export_model_record(str(directory / name), data, do_atomic_virial=atomic)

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
