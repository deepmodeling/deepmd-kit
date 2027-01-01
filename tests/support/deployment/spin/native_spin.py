# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical and archive checks for native-spin NiO deployments."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from tests.cases.data import (
    nio,
)
from tests.support.deployment.artifacts.expected import (
    energy_reference,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    source_model,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.infer import (
        Session,
    )


def freeze_native_spin(data: dict, archive: Path) -> None:
    """Check the deployed spin scheme, joint responses and fitted conditions."""
    from deepmd.deploy import (
        freeze,
    )

    model = source_model(data)
    info = freeze(model, archive).info
    assert info.type_map == ("Ni", "O")
    assert info.spin_scheme == "native"
    assert info.virtual_scale is None
    assert info.input_specs.keys() == model.input_specs.keys()
    for name, spec in model.input_specs.items():
        assert info.input_specs[name].axes == spec.axes
    for entry in info.entries:
        assert {
            "energy",
            "force",
            "force_mag",
            "virial",
            "atom_energy",
            "atom_virial",
        } <= entry.output_specs.keys()


def lammps_reference(session: Session) -> dict[str, np.ndarray]:
    """Evaluate the four-atom NiO system used for LAMMPS domain splits."""
    coord, spin, types = nio.four_sites()
    box = np.eye(3) * 13.0
    values = predict(session, coord, box, types, spin=spin)
    return {
        "coord": coord,
        "spin": spin,
        "atype": types,
        "box": box,
        "e": values["energy"],
        "ae": values["atom_energy"],
        "f": values["force"],
        "fm": values["force_mag"],
        "av": values["atom_virial"],
    }


def nio_reference(
    session: Session,
    coord: np.ndarray,
    cell: np.ndarray | None,
    label: str,
    **conditions: np.ndarray,
) -> tuple[dict[str, np.ndarray], float]:
    """Check one six-atom prediction and return its native arrays and total energy."""
    values = predict(session, coord, cell, nio.ATYPES, spin=nio.SPINS, **conditions)
    arrays = energy_reference(values)
    for key, value in values.items():
        assert np.isfinite(value).all(), f"{label}: non-finite {key}"

    # Vanishing residual projections would also suppress the nickel response.
    # The oxygen mask must instead give exact zeros despite its nonzero input.
    magnetic = nio.ATYPES == 0
    fm = values["force_mag"].reshape(nio.NATOMS, 3)
    nickel = np.max(np.abs(fm[magnetic]))
    oxygen = np.max(np.abs(fm[~magnetic]))
    assert nickel > 1e-6, f"{label}: insufficient nickel magnetic force {nickel:.3e}"
    assert oxygen == 0.0, f"{label}: nonzero oxygen magnetic force {oxygen:.3e}"
    return arrays, values["energy"].item()
