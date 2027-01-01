# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    ModelOutputs,
    QuantitySpec,
)
from deepmd.atomistic.virial import (
    stress_from_virial,
    symmetric_part,
)


@pytest.mark.cpu_ci
def test_packed_domains_and_contributions() -> None:
    slots = np.array([0, 1, 3])
    points = np.array([0, 2, 3])
    contributors = np.array([True, False, True])
    result = ModelOutputs(
        {
            "energy": np.array([1.0, 2.0]),
            "force": np.eye(3, dtype=np.float64),
            "density": np.array([1.0, 0.0, 1.0]),
        },
        {"energy": ENERGY, "force": FORCE, "density": QuantitySpec(("point",))},
        slot_offsets=slots,
        point_offsets=points,
        contributions={"energy": contributors},
    )
    with pytest.raises(ValueError, match="contribution"):
        ModelOutputs(
            {"energy": result["energy"]},
            {"energy": ENERGY},
            slot_offsets=slots,
            contributions={"energy": contributors[:2]},
        )
    assert result.row_offsets("energy") is None
    assert result.row_offsets("force") is slots
    assert result.row_offsets("density") is points
    assert result.contributions("energy") is contributors
    assert result.contributions("force") is None
    np.testing.assert_array_equal(result.valid("force"), [True, True, True])
    with pytest.raises(KeyError):
        result.contributions("virial")


@pytest.mark.cpu_ci
def test_named_domains_and_stress() -> None:
    force = np.zeros((2, 3, 3), dtype=np.float64)
    mask = np.array([[False, True, True], [True, False, True]])
    result = ModelOutputs({"force": force}, {"force": FORCE}, {"force": mask})
    assert result["force"] is force and result.valid("force") is mask
    with pytest.raises(ValueError, match="validity"):
        ModelOutputs({"force": force}, {"force": FORCE}, {"force": mask[0]})
    virial = np.tile(np.array([[2, 6, 0], [2, 0, 0], [0, 0, 2]]), (3, 1, 1))
    stress = stress_from_virial(symmetric_part(virial), np.array([1, 2, 4]))
    np.testing.assert_array_equal(stress[:, 1, 0], [-4, -2, -1])
    np.testing.assert_array_equal(stress[:, 0, 1], [-4, -2, -1])
