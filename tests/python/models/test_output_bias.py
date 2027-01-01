# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bias calibration, recovery, and projection onto model element tables."""

import unittest

import numpy as np
import pytest

from deepmd.dpmodel.elements.output_bias import (
    REFERENCE_SPIN_KEY,
    override_assigned_bias,
    preset_out_bias_rows,
    recover_nonfinite_preset_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)


class TestRecoverNonfinitePresetBias(unittest.TestCase):
    def test_recovers_only_assigned_nonfinite_cells(self) -> None:
        stored = np.array(
            [
                [[np.nan, 0, 0], [7, 0, 0], [np.inf, 0, 0]],
                [[1, np.nan, 3], [4, np.inf, 6], [7, 8, -np.inf]],
                [[np.nan, 0, 0], [1, 0, 0], [2, 0, 0]],
            ]
        )
        original = stored.copy()
        preset = {
            "energy": [[-10], [-13.6], [-3]],
            "tensor": [[10, 11, 12], None, [30, 31, 32]],
        }
        rows = recover_nonfinite_preset_bias(
            preset, ["O", "H", "B"], stored, ["energy", "tensor", "other"], [1, 3, 1]
        )
        np.testing.assert_array_equal(rows["energy"], [[-10], [7], [-3]])
        np.testing.assert_array_equal(
            rows["tensor"], [[1, 11, 3], [4, np.inf, 6], [7, 8, 32]]
        )
        self.assertNotIn("other", rows)
        np.testing.assert_array_equal(stored, original)

    def test_finite_adjusted_bias_needs_no_recovery(self) -> None:
        rows = recover_nonfinite_preset_bias(
            {"energy": [[-10], [-13.6]]},
            ["O", "H"],
            np.array([[[7.0], [8.0]]]),
            ["energy"],
            [1],
        )
        self.assertEqual(rows, {})


class TestPresetOutBiasRows(unittest.TestCase):
    def setUp(self) -> None:
        self.type_map = ["O", "H", "B"]
        self.preset = {
            "energy": [None, [-13.6], None],
            "dipole": [None, [1.0, 2.0, 3.0], None],
        }
        self.stored = np.arange(2 * 3 * 3, dtype=np.float64).reshape(2, 3, 3)
        self.keys = ["energy", "dipole"]
        self.sizes = [1, 3]

    def rows(self, observed: list[str], keep_unassigned: bool) -> dict[str, np.ndarray]:
        return preset_out_bias_rows(
            self.preset,
            self.type_map,
            observed,
            self.stored,
            self.keys,
            self.sizes,
            keep_unassigned,
        )

    def test_zero_or_stored_for_unassigned_types(self) -> None:
        rows = self.rows(["H"], keep_unassigned=False)
        np.testing.assert_array_equal(rows["energy"], [[0.0], [-13.6], [0.0]])
        np.testing.assert_array_equal(
            rows["dipole"], [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
        )
        rows = self.rows(["H"], keep_unassigned=True)
        np.testing.assert_array_equal(
            rows["energy"], [[self.stored[0, 0, 0]], [-13.6], [self.stored[0, 2, 0]]]
        )
        np.testing.assert_array_equal(
            rows["dipole"], [self.stored[1, 0], [1.0, 2.0, 3.0], self.stored[1, 2]]
        )

    def test_empty_table_still_declares_an_output(self) -> None:
        self.preset["energy"] = [None, None, None]
        with self.assertRaisesRegex(ValueError, r"energy.*\['H'\]"):
            self.rows(["H"], keep_unassigned=False)
        rows = self.rows([], keep_unassigned=False)
        np.testing.assert_array_equal(rows["energy"], np.zeros((3, 1)))

    def test_observed_types_must_be_assigned(self) -> None:
        with self.assertRaisesRegex(ValueError, r"energy.*\['O'\]"):
            self.rows(["O", "H"], keep_unassigned=False)

    def test_unknown_and_excluded_observed_types(self) -> None:
        # an observed name outside the type map is ignored and an excluded
        # type needs no preset
        rows = preset_out_bias_rows(
            self.preset,
            self.type_map,
            ["H", "Fe", "B"],
            self.stored,
            self.keys,
            self.sizes,
            keep_unassigned=False,
            contributing_types={0, 1},
        )
        np.testing.assert_array_equal(rows["energy"], [[0.0], [-13.6], [0.0]])
        with self.assertRaisesRegex(ValueError, r"energy.*\['B'\]"):
            self.rows(["H", "B"], keep_unassigned=False)


class TestRemapPresetOutBias(unittest.TestCase):
    def test_follows_out_bias_remap(self) -> None:
        old_map = ["O", "H", "B", "C"]
        preset = {"energy": [[1.0], None, [3.0], [4.0]]}
        reference = {"O": [1.0], "B": [3.0], "C": [4.0]}
        for new_map in (
            ["C", "O", "H", "B"],
            ["B", "N", "O"],
            ["N", "F"],
            ["H"],
        ):
            remapped = remap_preset_out_bias(
                preset, source_rows_for_target_types(old_map, new_map)
            )
            self.assertEqual(
                remapped["energy"], [reference.get(name) for name in new_map]
            )

    def test_spin_moments_follow_their_types(self) -> None:
        old_map = ["O", "H", "Fe"]
        preset = {
            "energy": [[1.0], None, [3.0]],
            REFERENCE_SPIN_KEY: [2.0, None, 4.0],
        }
        remapped = remap_preset_out_bias(
            preset, source_rows_for_target_types(old_map, ["Fe", "N", "O"])
        )
        self.assertEqual(remapped["energy"], [[3.0], None, [1.0]])
        self.assertEqual(remapped[REFERENCE_SPIN_KEY], [4.0, None, 2.0])

    def test_none(self) -> None:
        self.assertIsNone(remap_preset_out_bias(None, [0, 1]))


class TestOverrideAssignedBias(unittest.TestCase):
    def test_flattened_bias_against_shaped_preset(self) -> None:
        bias = np.arange(12, dtype=np.float64).reshape(3, 4)
        assigned = np.full((3, 2, 2), np.nan)
        assigned[1] = [[10.0, 11.0], [12.0, 13.0]]
        out = override_assigned_bias(bias, assigned)
        expected = bias.copy()
        expected[1] = [10.0, 11.0, 12.0, 13.0]
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(out.shape, bias.shape)
        # the input is left untouched
        self.assertEqual(bias[1, 0], 4.0)
        with self.assertRaises(ValueError):
            override_assigned_bias(bias, np.ones((3, 1)))

    def test_none(self) -> None:
        bias = np.ones((2, 3))
        self.assertIs(override_assigned_bias(bias, None), bias)


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_residual_bias_fit_for_unequal_compositions(descriptor: str) -> None:
    """The change in elemental offsets fits the residuals before recalibration."""
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    from ...cases.training.config import (
        se_a_water_model,
    )

    params = se_a_water_model()
    if descriptor == "dpa1":
        params["descriptor"] = {
            "type": "dpa1",
            "sel": 18,
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn": 4,
            "seed": 1,
        }
    model = build(params).to(DEVICE).eval()
    initial = np.array([[[0.75], [-1.25]]])
    model.set_out_bias(initial.copy())
    coord = np.array([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.1, 0.0]]])
    samples, residuals = [], []
    for types, label in (([0, 1], 2.5), ([0, 1, 1], -1.0)):
        sample = {
            "coord": coord[:, : len(types)],
            "atype": np.array([types]),
            "natoms": np.array([[len(types), len(types), 1, len(types) - 1]]),
            "energy": np.array([[label]]),
            "find_energy": np.float32(1.0),
        }
        samples.append(sample)
        prediction = forward_graph(
            model,
            torch.as_tensor(sample["coord"], device=DEVICE),
            torch.as_tensor(sample["atype"], device=DEVICE),
        )
        residuals.append(label - prediction["energy"].item())

    expected = np.linalg.lstsq([[1, 1], [1, 2]], residuals, rcond=None)[0]
    model.change_out_bias(samples, bias_adjust_mode="change-by-statistic")
    actual = model.get_out_bias().detach().cpu().numpy() - initial
    np.testing.assert_almost_equal(actual.ravel(), expected, decimal=10)
