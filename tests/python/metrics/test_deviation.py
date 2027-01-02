# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical domains and component norms for ensemble errors."""

import numpy as np
import pytest

from deepmd.atomistic.quantities import (
    ModelOutputs,
    ObservedValues,
)
from deepmd.metrics.deviation import (
    POTENTIAL_OUTPUTS,
    compare,
)


def test_relative_virial() -> None:
    """A rotation changes the components but preserves the full tensor norm."""
    real = np.array([[True, False, True], [True, True, True], [False] * 3])
    virial = np.zeros((3, 3, 3))
    virial[0, 0, 0] = 2
    virial[1, :2, :2] = 1.5
    virial[2] = np.nan
    force = np.zeros((*real.shape, 3))
    force[~real] = np.nan
    predictions = [
        ModelOutputs(
            {"energy": np.array([6, 9, 0]), "force": force, "virial": scale * virial},
            POTENTIAL_OUTPUTS,
        )
        for scale in (3, 1)
    ]
    with np.errstate(invalid="raise", divide="raise"):
        absolute = compare(predictions, real)
        np.testing.assert_equal(absolute["devi_v"], [1, 1, np.nan])
        spread = compare(predictions, real, relative_v=0.5)
        np.testing.assert_allclose(spread["relative_devi_v"], [0.4, 0.4, np.nan])
        np.testing.assert_equal(spread.valid("relative_devi_v"), [True, True, False])
        reference = compare(
            predictions,
            real,
            reference={
                "virial": virial,
                "energy": ObservedValues(
                    np.array([0, np.nan, 0]),
                    frame_present=np.array([True, False, True]),
                ),
            },
            relative_v=0.5,
        )
    np.testing.assert_allclose(reference["relative_devi_v"][:2], np.sqrt(2) / 1.5)
    assert not reference.valid("max_devi_f").any()
    np.testing.assert_equal(reference["devi_e"], [3, np.nan, np.nan])
    for level in (-1, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="relative_v"):
            compare(predictions, real, relative_v=level)


def test_force_spread_at_single_precision() -> None:
    """A repeated member has zero spread and a pair differs by half its separation."""
    force = np.array([[[1.7, 0, 0]]], dtype=np.float32)
    real = np.array([[True]])
    fields = {"energy": np.zeros(1), "virial": np.zeros((1, 3, 3)), "force": force}
    member = ModelOutputs(fields, POTENTIAL_OUTPUTS)
    assert compare([member] * 3, real)["max_devi_f"].item() == 0.0
    force[0, 0, 0] = 1
    other = force.copy()
    other[0, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    pair = [member, ModelOutputs({**fields, "force": other}, POTENTIAL_OUTPUTS)]
    assert compare(pair, real)["max_devi_f"].item() == np.finfo(np.float32).eps / 2
    invalid = ModelOutputs(fields, POTENTIAL_OUTPUTS, {"force": ~real})
    with pytest.raises(ValueError, match=r"Member 2.*force"):
        compare([member, invalid], real)


def test_relative_force_uses_double_precision_reference_norm() -> None:
    """The reference norm can exceed the range of a single-precision square."""
    real = np.array([[True]])
    fields = {
        "energy": np.zeros(1),
        "virial": np.zeros((1, 3, 3)),
        "force": np.zeros((1, 1, 3)),
    }
    reference = {"force": np.array([[[1e20, 0, 0]]], dtype=np.float32)}
    with np.errstate(over="raise"):
        result = compare(
            [ModelOutputs(fields, POTENTIAL_OUTPUTS)],
            real,
            reference=reference,
            relative=1.0,
        )
    assert result["max_relative_devi_f"].item() == 1.0
