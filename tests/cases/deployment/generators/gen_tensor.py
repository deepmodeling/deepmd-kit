#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze tensor models with their independent periodic reference arrays."""

import json

import numpy as np

from ...paths import (
    REFERENCE,
    model_dir,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    export_fixture,
)


def main() -> None:
    directory = model_dir(create=True)
    reference = REFERENCE / "tensor"
    for task in ("dipole", "polar"):
        export_fixture(reference / f"{task}.json", directory / f"deeptensor_{task}.pt2")
    case = json.loads((reference / "case.json").read_text())
    fields = (
        "dipole",
        "global_dipole",
        "force",
        "virial",
        "atom_virial",
        "polar",
        "global_polar",
        "mask",
    )
    arrays = {name: np.asarray(case[name]) for name in fields}
    write_expected_ref(directory / "deeptensor.expected", {"pbc": arrays}, __file__)


if __name__ == "__main__":
    main()
