# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conditioned model inputs and labels in the dpdata driver."""

from unittest.mock import (
    Mock,
)

import dpdata
import numpy as np
import pytest

from deepmd.driver import (
    DPDriver,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)


def _system() -> dpdata.System:
    return dpdata.System(
        data={
            "atom_names": ["O", "H"],
            "atom_numbs": [1, 1],
            "atom_types": np.array([0, 1]),
            "orig": np.zeros(3),
            "coords": np.tile([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], (2, 1, 1)),
            "nopbc": True,
            "cells": np.zeros((2, 3, 3)),
        }
    )


@pytest.mark.parametrize("has_spin", [False, True])
def test_conditioned_prediction(has_spin: bool) -> None:
    model = Mock(spec=DeepPot)
    model.get_type_map.return_value = ["H", "O"]
    model.has_spin = has_spin
    model.has_chg_spin_ebd.return_value = True
    system = _system()
    states = np.array([[0.0, 1.0], [1.0, 2.0]])
    system.data["charge_spin"] = states
    spins = np.arange(12.0).reshape(2, 2, 3)
    magnetic = -spins
    outputs = (np.zeros((2, 1)), np.zeros_like(spins), np.zeros((2, 9)))
    if has_spin:
        system.data["spins"] = spins
        outputs += (magnetic, np.ones((2, 2, 1), dtype=bool))
    model.eval.return_value = outputs
    result = system.predict(driver=DPDriver(model))

    inputs = model.eval.call_args.kwargs
    np.testing.assert_array_equal(inputs["atom_types"], [1, 0])
    np.testing.assert_array_equal(inputs["charge_spin"], states)
    assert inputs["cells"] is None
    assert result.data["atom_names"] == ["O", "H"]
    np.testing.assert_array_equal(result.data["atom_types"], [0, 1])
    assert "force_mags" not in system.data
    if has_spin:
        np.testing.assert_array_equal(inputs["spin"], spins)
        np.testing.assert_array_equal(result.data["force_mags"], magnetic)
        # Re-predicting on a spin-labeled system with a non-spin model must drop
        # stale magnetic forces from the new output while leaving the original
        # labels and input spins intact.
        model.has_spin = False
        model.eval.return_value = outputs[:3]
        second = result.predict(driver=DPDriver(model))
        assert "spin" not in model.eval.call_args.kwargs
        assert "force_mags" not in second.data
        np.testing.assert_array_equal(second.data["spins"], spins)
        np.testing.assert_array_equal(result.data["force_mags"], magnetic)
    else:
        assert "spin" not in inputs
        assert "force_mags" not in result.data


def test_missing_spins() -> None:
    model = Mock(spec=DeepPot)
    model.get_type_map.return_value = ["O", "H"]
    model.has_spin = True
    with pytest.raises(ValueError, match="spins"):
        DPDriver(model).label(_system().data)
    model.eval.assert_not_called()
