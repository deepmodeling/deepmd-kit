# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.definition.records import (
    normalize_preset_out_bias,
    resolve_preset_out_bias_tables,
)
from deepmd.dpmodel.elements.output_bias import (
    REFERENCE_CHARGE_SPIN_KEY,
    REFERENCE_SPIN_KEY,
    check_preset_out_bias,
)
from deepmd.files.model_tables import (
    bundled_preset_out_bias_tables,
    load_preset_out_bias_table,
)

pytestmark = pytest.mark.cpu_ci


class TestNormalizePresetOutBias(unittest.TestCase):
    def setUp(self) -> None:
        self.type_map = ["O", "H", "B"]

    def test_none(self) -> None:
        self.assertIsNone(normalize_preset_out_bias(None, self.type_map))

    def test_complex_array(self) -> None:
        with self.assertRaisesRegex(ValueError, "Complex preset"):
            normalize_preset_out_bias({"energy": np.array([1.0 + 3.0j])}, ["H"])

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

    def test_spin_moment_entries(self) -> None:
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
            {"energy": {"O": -3.0}, REFERENCE_CHARGE_SPIN_KEY: [[True, 3], None, None]},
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
            {"energy": [None, True, None]},
            {"energy": [None, np.inf, None]},
            {"energy": [None, -np.inf, None]},
            {"dipole": [None, [0.0, None, 2.0], None]},
        ):
            with self.assertRaises(ValueError):
                normalize_preset_out_bias(bad, self.type_map)


@pytest.mark.parametrize(
    "condition,key,expected",
    [
        ({"spin": 2}, REFERENCE_SPIN_KEY, 2.0),
        ({"charge": 0, "multiplicity": 3}, REFERENCE_CHARGE_SPIN_KEY, [0.0, 3.0]),
    ],
)
def test_reference_conditions(
    condition: dict, key: str, expected: float | list[float]
) -> None:
    types = ["O", "H", "B"]
    for entries in (
        {"O": {"value": -3.0, **condition}, "H": -13.6},
        [{"value": [-3.0], **condition}, -13.6, None],
    ):
        out = normalize_preset_out_bias({"energy": entries}, types)
        assert out == {"energy": [[-3.0], [-13.6], None], key: [expected, None, None]}
        check_preset_out_bias(out, ["energy"])
        assert normalize_preset_out_bias(out, types) == out
        assert normalize_preset_out_bias(json.loads(json.dumps(out)), types) == out


class TestBundledTables(unittest.TestCase):
    def test_omol25_names_the_neutral_ground_state(self) -> None:
        # the table is computed from neutral ground-state atoms, so every
        # entry names the charge and the Hund multiplicity of its atom
        from deepmd.dpmodel.elements.configuration import (
            unpaired_electrons,
        )

        table = load_preset_out_bias_table("omol25")
        elements = list(table)
        multiplicities = (unpaired_electrons(elements) + 1).tolist()
        for name, multiplicity in zip(elements, multiplicities, strict=True):
            entry = table[name]
            self.assertEqual(set(entry), {"value", "charge", "multiplicity"})
            self.assertEqual(entry["charge"], 0)
            self.assertEqual(entry["multiplicity"], multiplicity)
            self.assertTrue(np.isfinite(entry["value"]))
        # the tables of materials data are computed under one common setting
        # and name no condition
        for name in ("omat24", "omc25", "odac25", "openmd", "mptraj"):
            for value in load_preset_out_bias_table(name).values():
                self.assertNotIsInstance(value, dict, name)


@pytest.mark.parametrize(
    "name,elements,expected",
    [
        (
            "domain_cluster",
            ["Au", "Al", "Cu", "H"],
            [[-901.9377033597224], [-52.96613964130058], [-1306.1758472225818], None],
        ),
        (
            "openmd",
            ["O", "H", "La", "Bi", "Pu"],
            [
                [-443.0343602483389],
                [-12.560490553805243],
                [-950.8377156904378],
                [-6345.199411321936],
                None,
            ],
        ),
    ],
)
def test_material_table_projection(
    name: str, elements: list[str], expected: list
) -> None:
    table = load_preset_out_bias_table(name)
    if name == "domain_cluster":
        assert set(table) == {"Al", "Si", "Ni", "Cu", "Ru", "Pd", "Ag", "Pt", "Au"}
    else:
        assert len(table) == 83
    assert normalize_preset_out_bias({"energy": name}, elements)["energy"] == expected
    config = {"type_map": ["H"], "preset_out_bias": {"energy": name}}
    assert resolve_preset_out_bias_tables(config)["preset_out_bias"] == {
        "energy": table
    }


def test_table_name_and_file_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    custom = {"H": -13.6, "B": None, "C": 3.0}
    table = tmp_path / "omat24"
    table.write_text(json.dumps(custom))
    assert load_preset_out_bias_table("./omat24") == custom
    assert (
        load_preset_out_bias_table("omat24")
        == bundled_preset_out_bias_tables()["omat24"]
    )
    out = normalize_preset_out_bias({"energy": "omat24"}, ["O", "H", "Po"])
    assert out["energy"] == [[-1.54797136], [-1.11700253], None]
    for path in (str(table), "./omat24"):
        out = normalize_preset_out_bias({"energy": path}, ["O", "H", "B"])
        assert out["energy"] == [None, [-13.6], None]
    Path("list.json").write_text("[1, 2]")
    for invalid in ("list.json", "no_such_table.json"):
        with pytest.raises(ValueError):
            load_preset_out_bias_table(invalid)


def test_resolved_tables_are_independent(tmp_path: Path) -> None:
    table = tmp_path / "energy_bias.json"
    table.write_text(json.dumps({"H": -13.6}))
    single = {"type_map": ["H"], "preset_out_bias": {"energy": str(table)}}
    expected = {"energy": {"H": -13.6}}
    assert resolve_preset_out_bias_tables(single)["preset_out_bias"] == expected
    assert single["preset_out_bias"] == {"energy": str(table)}
    multi = {
        "preset_out_bias": {"energy": str(table)},
        "model_dict": {
            "a": single,
            "b": {"type_map": ["H"], "preset_out_bias": {"energy": {"H": 1.0}}},
            "c": {"type_map": ["H"]},
            "d": {"type": "linear_ener", "models": [single]},
        },
    }
    original = deepcopy(multi)
    out = resolve_preset_out_bias_tables(multi)
    branches = out["model_dict"]
    assert branches["a"]["preset_out_bias"] == expected
    branches["a"]["preset_out_bias"]["energy"]["H"] = 42.0
    assert out["preset_out_bias"] == expected
    assert branches["d"]["models"][0]["preset_out_bias"] == expected
    for key in ("b", "c"):
        assert branches[key] == original["model_dict"][key]
    assert multi == original


def test_unresolved_and_inline_values_are_preserved() -> None:
    # Shared names resolve during multi-task preprocessing.
    for config in (
        {
            "shared_dict": {"bias": {"energy": {"H": -13.6}}},
            "model_dict": {"a": {"type_map": ["H"], "preset_out_bias": "bias"}},
        },
        {"type_map": ["H"], "preset_out_bias": {"energy": [1.0]}},
        {"type_map": ["H"]},
    ):
        original = deepcopy(config)
        assert resolve_preset_out_bias_tables(config) == original
        assert config == original
