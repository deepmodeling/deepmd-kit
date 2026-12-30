# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np

from deepmd.config.output_bias import (
    bundled_preset_out_bias_tables,
    load_preset_out_bias_table,
    normalize_preset_out_bias,
    resolve_preset_out_bias_tables,
)
from deepmd.dpmodel.elements.output_bias import (
    REFERENCE_CHARGE_SPIN_KEY,
    REFERENCE_SPIN_KEY,
    check_preset_out_bias,
    override_assigned_bias,
    preset_out_bias_rows,
    recover_nonfinite_preset_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    get_index_between_two_maps,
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


class TestNormalizePresetOutBias(unittest.TestCase):
    def setUp(self) -> None:
        self.type_map = ["O", "H", "B"]

    def test_none(self) -> None:
        self.assertIsNone(normalize_preset_out_bias(None, self.type_map))

    def test_list_form(self) -> None:
        preset = {"energy": [None, "1.", 3], "dipole": [None, [0, 1, 2], None]}
        out = normalize_preset_out_bias(preset, self.type_map)
        self.assertEqual(out["energy"], [None, [1.0], [3.0]])
        self.assertEqual(out["dipole"], [None, [0.0, 1.0, 2.0], None])
        # the configuration dict is left untouched
        self.assertEqual(preset["energy"], [None, "1.", 3])

    def test_element_dict_form(self) -> None:
        out = normalize_preset_out_bias(
            {"energy": {"B": 3.0, "H": [1.0]}, "dipole": {}}, self.type_map
        )
        self.assertEqual(out["energy"], [None, [1.0], [3.0]])
        self.assertEqual(out["dipole"], [None, None, None])

    def test_array_entries(self) -> None:
        out = normalize_preset_out_bias(
            {
                "polar": [np.eye(2), None, np.array(4.0)],
                "energy": np.array([[1.0], [2.0], [3.0]]),
            },
            self.type_map,
        )
        self.assertEqual(out["polar"], [[[1.0, 0.0], [0.0, 1.0]], None, [4.0]])
        self.assertEqual(out["energy"], [[1.0], [2.0], [3.0]])

    def test_idempotent_and_json_round_trip(self) -> None:
        out = normalize_preset_out_bias(
            {"energy": {"H": -13.6}, "polar": {"O": [[1.0, 0.0], [0.0, 1.0]]}},
            self.type_map,
        )
        self.assertEqual(normalize_preset_out_bias(out, self.type_map), out)
        self.assertEqual(
            normalize_preset_out_bias(json.loads(json.dumps(out)), self.type_map), out
        )

    def test_unknown_elements_ignored(self) -> None:
        out = normalize_preset_out_bias(
            {"energy": {"C": 3.0, "H": -13.6, "B": None}}, self.type_map
        )
        self.assertEqual(out["energy"], [None, [-13.6], None])

    def test_json_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "energy_bias.json"
            table.write_text(json.dumps({"H": -13.6, "B": None, "C": 3.0}))
            out = normalize_preset_out_bias({"energy": str(table)}, self.type_map)
            self.assertEqual(out["energy"], [None, [-13.6], None])
            # a relative path resolves against the working directory
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                out = normalize_preset_out_bias(
                    {"energy": "energy_bias.json"}, self.type_map
                )
            finally:
                os.chdir(cwd)
            self.assertEqual(out["energy"], [None, [-13.6], None])
            (Path(tmp) / "list.json").write_text("[1, 2]")
            with self.assertRaises(ValueError):
                normalize_preset_out_bias(
                    {"energy": str(Path(tmp) / "list.json")}, self.type_map
                )

    def test_spin_moment_entries(self) -> None:
        # a moment is named with the value, in the dict and in the list form
        for preset in (
            {"energy": {"O": {"value": -3.0, "spin": 2}, "H": -13.6}},
            {"energy": [{"value": [-3.0], "spin": 2.0}, -13.6, None]},
        ):
            out = normalize_preset_out_bias(preset, self.type_map)
            self.assertEqual(out["energy"], [[-3.0], [-13.6], None])
            self.assertEqual(out[REFERENCE_SPIN_KEY], [2.0, None, None])
            # the moments are not an output of the model
            check_preset_out_bias(out, ["energy"])
            self.assertEqual(normalize_preset_out_bias(out, self.type_map), out)
            self.assertEqual(
                normalize_preset_out_bias(json.loads(json.dumps(out)), self.type_map),
                out,
            )
        # outputs that name the same moment of a type agree
        out = normalize_preset_out_bias(
            {
                "energy": {"O": {"value": -3.0, "spin": 2.0}},
                "dos": {"O": {"value": 1.0, "spin": 2.0}, "B": {"value": 0.5}},
            },
            self.type_map,
        )
        self.assertEqual(out[REFERENCE_SPIN_KEY], [2.0, None, None])
        self.assertEqual(out["dos"], [[1.0], None, [0.5]])
        # a preset without a moment keeps the plain canonical form
        self.assertNotIn(
            REFERENCE_SPIN_KEY,
            normalize_preset_out_bias(
                {"energy": {"O": {"value": -3.0}}}, self.type_map
            ),
        )

    def test_spin_moment_errors(self) -> None:
        for bad in (
            {"energy": {"O": {"spin": 2.0}}},
            {"energy": {"O": {"value": None, "spin": 2.0}}},
            {"energy": {"O": {"value": -3.0, "moment": 2.0}}},
            {"energy": {"O": {"value": -3.0, "spin": -1.0}}},
            {"energy": {"O": {"value": -3.0, "spin": np.inf}}},
            {"energy": {"O": {"value": -3.0, "spin": [0.0, 0.0, 2.0]}}},
            {"energy": {"O": {"value": -3.0, "spin": True}}},
            {
                "energy": {"O": {"value": -3.0, "spin": 2.0}},
                "dos": {"O": {"value": 1.0, "spin": 1.0}},
            },
            {"energy": {"O": -3.0}, REFERENCE_SPIN_KEY: [2.0]},
        ):
            with self.assertRaises(ValueError):
                normalize_preset_out_bias(bad, self.type_map)

    def test_charge_spin_condition_entries(self) -> None:
        # the condition of the isolated atom is named with the value, in the
        # dict and in the list form
        for preset in (
            {
                "energy": {
                    "O": {"value": -3.0, "charge": 0, "multiplicity": 3},
                    "H": -13.6,
                }
            },
            {
                "energy": [
                    {"value": [-3.0], "charge": 0, "multiplicity": 3},
                    -13.6,
                    None,
                ]
            },
        ):
            out = normalize_preset_out_bias(preset, self.type_map)
            self.assertEqual(out["energy"], [[-3.0], [-13.6], None])
            self.assertEqual(out[REFERENCE_CHARGE_SPIN_KEY], [[0.0, 3.0], None, None])
            check_preset_out_bias(out, ["energy"])
            self.assertEqual(normalize_preset_out_bias(out, self.type_map), out)
            self.assertEqual(
                normalize_preset_out_bias(json.loads(json.dumps(out)), self.type_map),
                out,
            )
        # a value, a moment and a condition belong to one atom
        out = normalize_preset_out_bias(
            {
                "energy": {
                    "B": {"value": -3.0, "spin": 1.0, "charge": 0, "multiplicity": 2}
                }
            },
            self.type_map,
        )
        self.assertEqual(out[REFERENCE_SPIN_KEY], [None, None, 1.0])
        self.assertEqual(out[REFERENCE_CHARGE_SPIN_KEY], [None, None, [0.0, 2.0]])
        # outputs that name the same condition of a type agree
        out = normalize_preset_out_bias(
            {
                "energy": {"O": {"value": -3.0, "charge": 1, "multiplicity": 2}},
                "dos": {"O": {"value": 1.0, "charge": 1, "multiplicity": 2}},
            },
            self.type_map,
        )
        self.assertEqual(out[REFERENCE_CHARGE_SPIN_KEY], [[1.0, 2.0], None, None])
        self.assertNotIn(
            REFERENCE_CHARGE_SPIN_KEY,
            normalize_preset_out_bias(
                {"energy": {"O": {"value": -3.0}}}, self.type_map
            ),
        )

    def test_charge_spin_condition_errors(self) -> None:
        for bad in (
            # a condition is a pair
            {"energy": {"O": {"value": -3.0, "charge": 0}}},
            {"energy": {"O": {"value": -3.0, "multiplicity": 3}}},
            # no table row answers a non-integral state
            {"energy": {"O": {"value": -3.0, "charge": 0, "multiplicity": 2.5}}},
            {"energy": {"O": {"value": -3.0, "charge": 0.5, "multiplicity": 3}}},
            # a boolean is not an integer, although it converts like one
            {"energy": {"O": {"value": -3.0, "charge": True, "multiplicity": 3}}},
            {"energy": {"O": {"value": -3.0, "charge": 0, "multiplicity": True}}},
            # one type names two conditions
            {
                "energy": {"O": {"value": -3.0, "charge": 0, "multiplicity": 3}},
                "dos": {"O": {"value": 1.0, "charge": 0, "multiplicity": 1}},
            },
            {"energy": {"O": -3.0}, REFERENCE_CHARGE_SPIN_KEY: [[0.0, 3.0]]},
        ):
            with self.assertRaises(ValueError):
                normalize_preset_out_bias(bad, self.type_map)

    def test_errors(self) -> None:
        for bad in (
            {"energy": [None]},
            {"energy": 1.0},
            {"energy": [None, 1.0 + 2.0j, None]},
            {"energy": [None, "1.0 + 2.0j", None]},
            {"energy": [None, np.inf, None]},
            {"energy": [None, -np.inf, None]},
            {"dipole": [None, [0.0, None, 2.0], None]},
        ):
            with self.assertRaises(ValueError):
                normalize_preset_out_bias(bad, self.type_map)


class TestBundledTables(unittest.TestCase):
    def test_omol25_names_the_neutral_ground_state(self) -> None:
        # the table is computed from neutral ground-state atoms, so every
        # entry names the charge and the Hund multiplicity of its atom
        from deepmd.dpmodel.elements.vacuum_reference import (
            unpaired_electrons,
        )

        table = load_preset_out_bias_table("omol25")
        elements = list(table)
        multiplicities = (unpaired_electrons(elements) + 1).tolist()
        for name, multiplicity in zip(elements, multiplicities, strict=True):
            self.assertEqual(
                table[name],
                {
                    "value": table[name]["value"],
                    "charge": 0,
                    "multiplicity": multiplicity,
                },
            )
        # the tables of materials data are computed under one common setting
        # and name no condition
        for name in ("omat24", "omc25", "odac25", "openmd", "mptraj"):
            for value in load_preset_out_bias_table(name).values():
                self.assertNotIsInstance(value, dict, name)

    def test_domain_cluster(self) -> None:
        table = load_preset_out_bias_table("domain_cluster")
        self.assertEqual(
            set(table), {"Al", "Si", "Ni", "Cu", "Ru", "Pd", "Ag", "Pt", "Au"}
        )
        out = normalize_preset_out_bias(
            {"energy": "domain_cluster"}, ["Au", "Al", "Cu", "H"]
        )
        self.assertEqual(
            out["energy"],
            [[-901.9377033597224], [-52.96613964130058], [-1306.1758472225818], None],
        )
        resolved = resolve_preset_out_bias_tables(
            {"preset_out_bias": {"energy": "domain_cluster"}}
        )
        self.assertEqual(resolved["preset_out_bias"], {"energy": table})

    def test_openmd(self) -> None:
        table = load_preset_out_bias_table("openmd")
        self.assertEqual(len(table), 83)
        out = normalize_preset_out_bias(
            {"energy": "openmd"}, ["O", "H", "La", "Bi", "Pu"]
        )
        self.assertEqual(
            out["energy"],
            [
                [-443.0343602483389],
                [-12.560490553805243],
                [-950.8377156904378],
                [-6345.199411321936],
                None,
            ],
        )
        config = {"type_map": ["H"], "preset_out_bias": {"energy": "openmd"}}
        resolved = resolve_preset_out_bias_tables(config)
        self.assertEqual(resolved["preset_out_bias"], {"energy": table})

    def test_name_before_path(self) -> None:
        tables = bundled_preset_out_bias_tables()
        self.assertEqual(load_preset_out_bias_table("omat24"), tables["omat24"])
        # an element of the type map outside the table stays unassigned
        out = normalize_preset_out_bias({"energy": "omat24"}, ["O", "H", "Po"])
        self.assertEqual(out["energy"], [[-1.54797136], [-1.11700253], None])
        config = {"type_map": ["H"], "preset_out_bias": {"energy": "omol25"}}
        resolved = resolve_preset_out_bias_tables(config)["preset_out_bias"]
        self.assertEqual(resolved, {"energy": tables["omol25"]})
        with self.assertRaises(ValueError):
            load_preset_out_bias_table("no_such_table.json")


class TestResolvePresetOutBiasTables(unittest.TestCase):
    def test_single_and_multi_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "energy_bias.json"
            table.write_text(json.dumps({"H": -13.6}))
            single = {"type_map": ["H"], "preset_out_bias": {"energy": str(table)}}
            out = resolve_preset_out_bias_tables(single)
            self.assertEqual(out["preset_out_bias"], {"energy": {"H": -13.6}})
            # the configuration passed in is left untouched
            self.assertEqual(single["preset_out_bias"], {"energy": str(table)})
            multi = {
                "preset_out_bias": {"energy": str(table)},
                "model_dict": {
                    "a": single,
                    "b": {"type_map": ["H"], "preset_out_bias": {"energy": {"H": 1.0}}},
                    "c": {"type_map": ["H"]},
                    "d": {"type": "linear_ener", "models": [single]},
                },
            }
            out = resolve_preset_out_bias_tables(multi)
            # a preset next to model_dict is resolved as well
            self.assertEqual(out["preset_out_bias"], {"energy": {"H": -13.6}})
            self.assertEqual(
                out["model_dict"]["a"]["preset_out_bias"], {"energy": {"H": -13.6}}
            )
            child = out["model_dict"]["d"]["models"][0]
            self.assertEqual(child["preset_out_bias"], {"energy": {"H": -13.6}})
            self.assertEqual(single["preset_out_bias"], {"energy": str(table)})
            self.assertIs(out["model_dict"]["b"], multi["model_dict"]["b"])
            self.assertIs(out["model_dict"]["c"], multi["model_dict"]["c"])

    def test_shared_reference(self) -> None:
        # A branch that names an entry of shared_dict receives its preset
        # from the multi-task preprocessing.
        multi = {
            "shared_dict": {"bias": {"energy": {"H": -13.6}}},
            "model_dict": {"a": {"type_map": ["H"], "preset_out_bias": "bias"}},
        }
        out = resolve_preset_out_bias_tables(multi)
        self.assertIs(out["model_dict"]["a"], multi["model_dict"]["a"])

    def test_without_tables(self) -> None:
        config = {"type_map": ["H"], "preset_out_bias": {"energy": [1.0]}}
        self.assertIs(resolve_preset_out_bias_tables(config), config)
        config = {"type_map": ["H"]}
        self.assertIs(resolve_preset_out_bias_tables(config), config)


class TestPresetOutBiasRows(unittest.TestCase):
    def setUp(self) -> None:
        self.type_map = ["O", "H", "B"]
        self.preset = normalize_preset_out_bias(
            {"energy": {"H": -13.6}, "dipole": {"H": [1.0, 2.0, 3.0]}}, self.type_map
        )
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

    def test_unassigned_output_is_not_fixed(self) -> None:
        self.preset = normalize_preset_out_bias(
            {"energy": [None, None, None], "dipole": {"H": [1.0, 2.0, 3.0]}},
            self.type_map,
        )
        self.assertEqual(list(self.rows(["H"], keep_unassigned=False)), ["dipole"])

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
            excluded_types=[2],
        )
        np.testing.assert_array_equal(rows["energy"], [[0.0], [-13.6], [0.0]])
        with self.assertRaisesRegex(ValueError, r"energy.*\['B'\]"):
            self.rows(["H", "B"], keep_unassigned=False)


class TestRemapPresetOutBias(unittest.TestCase):
    def test_follows_out_bias_remap(self) -> None:
        old_map = ["O", "H", "B", "C"]
        preset = normalize_preset_out_bias(
            {"energy": {"O": 1.0, "B": 3.0, "C": 4.0}}, old_map
        )
        # per-type reference values in the layout of a stored out_bias
        out_bias = np.array([1.0, np.nan, 3.0, 4.0])
        for new_map in (
            ["C", "O", "H", "B"],
            ["B", "N", "O"],
            ["N", "F"],
            ["H"],
        ):
            remap_index, _ = get_index_between_two_maps(old_map, new_map)
            remapped = remap_preset_out_bias(preset, remap_index)["energy"]
            reference = np.concatenate([out_bias, np.full(len(new_map), np.nan)])[
                remap_index
            ]
            self.assertEqual(len(remapped), len(new_map))
            for got, want in zip(remapped, reference, strict=True):
                if np.isnan(want):
                    self.assertIsNone(got)
                else:
                    self.assertEqual(got, [want])

    def test_spin_moments_follow_their_types(self) -> None:
        old_map = ["O", "H", "Fe"]
        preset = normalize_preset_out_bias(
            {
                "energy": {
                    "O": {"value": 1.0, "spin": 2.0},
                    "Fe": {"value": 3.0, "spin": 4.0},
                }
            },
            old_map,
        )
        remap_index, _ = get_index_between_two_maps(old_map, ["Fe", "N", "O"])
        remapped = remap_preset_out_bias(preset, remap_index)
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

    def test_none(self) -> None:
        bias = np.ones((2, 3))
        self.assertIs(override_assigned_bias(bias, None), bias)
