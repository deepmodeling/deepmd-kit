# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for named model presets and their expansion."""

import copy
import logging

import pytest

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.multi_task import (
    preprocess_shared_params,
)
from deepmd.config.presets import (
    MODEL_PRESETS,
    PERIODIC_TABLE,
    expand_model_preset,
    get_model_preset,
)
from deepmd.utils.argcheck import (
    normalize,
)

TRAINING = {"training_data": {"systems": ["fake"]}, "numb_steps": 10}


def _normalize_model(model: dict) -> dict:
    config = {"model": copy.deepcopy(model), "training": copy.deepcopy(TRAINING)}
    return normalize(config)["model"]


@pytest.mark.parametrize("name", sorted(MODEL_PRESETS))
def test_every_preset_expands_to_a_valid_model(name: str) -> None:
    model = expand_model_preset({"preset": name})
    assert "preset" not in model
    assert "bridging_method" not in model
    assert model["type_map"] == list(PERIODIC_TABLE)
    assert len(model["type_map"]) == 118
    normalized = _normalize_model(model)
    if name.startswith("dpa4c-"):
        assert normalized["type"] == "standard"
        assert normalized["descriptor"]["type"] == "dpa4c"
        assert normalized["fitting_net"]["type"] == "ener"
    else:
        assert normalized["type"] == "dpa4"
        assert normalized["descriptor"]["type"] == "dpa4"
        assert normalized["fitting_net"]["type"] == "dpa4_ener"


def test_explicit_entries_override_and_supplement(caplog) -> None:
    model = {
        "preset": "dpa4-nano-v20260911",
        "type_map": ["O", "H"],
        "descriptor": {"rcut": 5.0, "use_amp": True, "seed": 1},
        "fitting_net": {"seed": 1},
        "data_stat_protect": 0.005,
    }
    original = copy.deepcopy(model)
    with caplog.at_level(logging.INFO, logger="deepmd.config.presets"):
        expanded = expand_model_preset(model)
    assert model == original
    preset = get_model_preset("dpa4-nano-v20260911")

    assert "preset" not in expanded
    assert expanded["type"] == "dpa4"
    assert expanded["type_map"] == ["O", "H"]
    assert expanded["descriptor"]["rcut"] == 5.0
    assert expanded["descriptor"]["use_amp"] is True
    assert expanded["descriptor"]["seed"] == 1
    for key, value in preset["descriptor"].items():
        if key != "rcut":
            assert expanded["descriptor"][key] == value
    assert expanded["fitting_net"] == {**preset["fitting_net"], "seed": 1}
    assert expanded["data_stat_protect"] == 0.005
    _normalize_model(expanded)

    # Only entries that change a preset value are reported as overrides.
    assert "type_map" in caplog.text
    assert "descriptor.rcut" in caplog.text
    assert "use_amp" not in caplog.text


def test_expansion_is_idempotent_and_a_noop_without_preset() -> None:
    plain = {
        "type_map": ["O"],
        "descriptor": {"type": "se_e2_a", "sel": [10]},
        "fitting_net": {"neuron": [4]},
    }
    assert expand_model_preset(plain) is plain
    multi = {"shared_dict": {}, "model_dict": {"a": copy.deepcopy(plain)}}
    assert expand_model_preset(multi) is multi
    expanded = expand_model_preset({"preset": "dpa4c-neo-v20260911"})
    assert expand_model_preset(expanded) is expanded


def test_restart_resolves_presets_from_recorded_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart preserves the saved model and explicit overrides without a catalog."""
    name = "dpa4.5-nano-v20261111"
    saved = _normalize_model(
        expand_model_preset(
            {
                "preset": name,
                "type_map": ["O", "H"],
                "bridging_method": "nlh",
                "descriptor": {"rcut": 5.125, "use_amp": True},
                "pair_exclude_types": [[0, 1]],
            }
        )
    )
    monkeypatch.delitem(MODEL_PRESETS, name)
    options = {"preset": name, "bridging_method": "none", "pair_exclude_types": []}
    single = {**options, "descriptor": {"use_amp": False}}
    restored = expand_model_preset(single, recorded=saved)
    assert restored["descriptor"] == {**saved["descriptor"], "use_amp": False}
    assert restored["bridging_method"] == "none"
    assert restored["pair_exclude_types"] == []
    assert saved["bridging_method"] == "nlh"
    assert saved["descriptor"]["use_amp"]

    shared = {
        **options,
        "descriptor": "backbone:0",
        "shared_dict": {"backbone": single["descriptor"]},
        "model_dict": {"a": {}, "b": {}},
    }
    other = {**saved, "fitting_net": {**saved["fitting_net"], "seed": 0}}
    expanded = expand_model_preset(
        shared, recorded={"model_dict": {"a": saved, "b": other}}
    )
    processed, links = preprocess_shared_params(expanded)
    assert set(links) == {"backbone"}
    assert processed["model_dict"]["a"] == restored
    assert processed["model_dict"]["b"] == {
        **restored,
        "fitting_net": other["fitting_net"],
    }


def test_unknown_or_malformed_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        expand_model_preset({"preset": "dpa4-huge-v20260911"})
    with pytest.raises(ValueError, match="must be a string"):
        expand_model_preset({"preset": 3})


@pytest.mark.parametrize(
    ("preset", "alias"),
    [("dpa4.5-nano-v20261111", "SeZM"), ("dpa4c-mini-v20261111", "DPA4C")],
)
def test_shared_property_and_energy_presets(preset: str, alias: str) -> None:
    """A shared property head replaces the energy fitting and its defaults."""
    head = {"type": "property", "property_name": "gap"}
    config = expand_model_preset(
        {
            "preset": preset,
            "type_map": ["O", "H"],
            "descriptor": "backbone:0",
            "bridging_method": "nlh",
            "bridging_clamp": 0.65,
            "bridging_support": 2,
            "shared_dict": {"backbone": {"type": alias, "seed": 23}, "output": head},
            "model_dict": {"energy": {}, "gap": {"fitting_net": "output"}},
        }
    )
    processed, _ = preprocess_shared_params(config)
    energy = processed["model_dict"]["energy"]
    prop = processed["model_dict"]["gap"]
    assert energy["descriptor"] == prop["descriptor"]
    assert prop["descriptor"]["type"] == get_model_preset(preset)["descriptor"]["type"]
    assert energy["bridging_method"] == prop["bridging_method"] == "nlh"
    assert energy["bridging_support"] == prop["bridging_support"] == 2
    assert energy["bridging_clamp"] == prop["bridging_clamp"] == 0.65
    assert energy["fitting_net"]["vacuum_ref"]
    assert prop["fitting_net"] == head
    resolved = _normalize_model(prop)
    assert resolved == _normalize_model(resolved)
    assert resolved["fitting_net"]["resnet_dt"]
    prop["fitting_net"]["resnet_dt"] = False
    assert not _normalize_model(prop)["fitting_net"]["resnet_dt"]


def test_multi_task_branches_expand_with_shared_references() -> None:
    model = {
        "preset": "dpa4-mini-v20260911",
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"type": "dpa4", "rcut": 6.0},
        },
        "model_dict": {
            "water_1": {
                "type_map": "type_map",
                "descriptor": "descriptor",
                "fitting_net": {"seed": 2},
            },
            "water_2": {
                "preset": "dpa4-neo-v20260911",
                "type_map": "type_map",
            },
        },
    }
    expanded = expand_model_preset(model)
    assert "preset" not in expanded
    # The shared descriptor is the mini descriptor with the explicit keys on top.
    mini = get_model_preset("dpa4-mini-v20260911")
    assert expanded["shared_dict"]["descriptor"] == {**mini["descriptor"], "rcut": 6.0}
    assert expanded["shared_dict"]["type_map"] == ["O", "H"]

    water_1 = expanded["model_dict"]["water_1"]
    assert "preset" not in water_1
    assert water_1["type"] == "dpa4"
    # Shared-dict references are kept for the multi-task preprocessing.
    assert water_1["type_map"] == "type_map"
    assert water_1["descriptor"] == "descriptor"
    assert water_1["fitting_net"] == {**mini["fitting_net"], "seed": 2}

    water_2 = expanded["model_dict"]["water_2"]
    assert "preset" not in water_2
    assert water_2["type_map"] == "type_map"
    assert water_2["descriptor"]["lmax"] == 3
    assert water_2["descriptor"]["n_focus"] == 2


def test_preset_catalog() -> None:
    catalog = {
        ("dpa4", "v20260820"): ("nano", "mini", "neo", "air", "plus", "pro"),
        ("dpa4", "v20260911"): (
            "nano",
            "mini",
            "neo",
            "air",
            "plus",
            "pro",
            "max",
            "ultra",
        ),
        ("dpa4.5", "v20261111"): ("nano", "mini", "neo", "air", "plus", "pro", "max"),
        ("dpa4c", "v20260901"): ("nano", "mini", "neo", "air", "plus"),
        ("dpa4c", "v20260911"): (
            "nano",
            "mini",
            "neo",
            "air",
            "plus",
            "mini-duo",
            "neo-duo",
            "air-duo",
            "plus-duo",
        ),
        ("dpa4c", "v20261111"): (
            "nano",
            "mini",
            "neo",
            "air",
            "plus",
            "mini-duo",
            "neo-duo",
            "air-duo",
            "plus-duo",
        ),
    }
    assert set(MODEL_PRESETS) == {
        f"{family}-{grade}-{version}"
        for (family, version), grades in catalog.items()
        for grade in grades
    }


@pytest.mark.parametrize(
    ("family", "version", "options"),
    [
        (
            "dpa4",
            "v20260820",
            {"edge_norm": True, "sandwich_norm": [False, True, True, False]},
        ),
        (
            "dpa4",
            "v20260911",
            {
                "edge_norm": [False, False, True],
                "sandwich_norm": [True, False, True, False],
                "env_exp": 5,
                "basis_type": "gaussian/fix",
            },
        ),
        (
            "dpa4.5",
            "v20261111",
            {
                "edge_norm": [False, False, True],
                "sandwich_norm": [True, False, True, False],
                "env_exp": 5,
                "basis_type": "gaussian/fix",
                "density_floor": 8.0,
                "readout_norm": True,
                "parity": True,
                "kmax": 0,
                "message_node_so3": False,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
            },
        ),
        ("dpa4c", "v20260901", {"basis_type": "bessel"}),
        ("dpa4c", "v20260911", {"basis_type": "gaussian/fix"}),
        (
            "dpa4c",
            "v20261111",
            {"basis_type": "gaussian/fix", "density_floor": 8.0},
        ),
    ],
)
def test_version_descriptor_options(family: str, version: str, options: dict) -> None:
    for name in MODEL_PRESETS:
        if name.startswith(f"{family}-") and name.endswith(f"-{version}"):
            descriptor = _normalize_model(get_model_preset(name))["descriptor"]
            assert {key: descriptor[key] for key in options} == options


@pytest.mark.parametrize("name", [name for name in MODEL_PRESETS if "-duo-" in name])
def test_duo_preset_adds_one_block_to_its_grade(name: str) -> None:
    single = get_model_preset(name.replace("-duo-", "-"))
    duo = get_model_preset(name)
    assert duo["descriptor"] == {**single["descriptor"], "n_blocks": 2}
    assert duo["fitting_net"] == single["fitting_net"]
    assert duo.get("bridging_method") == single.get("bridging_method")


def test_presets_carry_no_runtime_options() -> None:
    for name, preset in MODEL_PRESETS.items():
        for region in ("descriptor", "fitting_net"):
            for key in ("use_amp", "seed", "sel", "trainable"):
                assert key not in preset[region], (name, region, key)
        assert "so2_layers" not in preset["descriptor"], name
        if name.startswith("dpa4.5-"):
            assert preset["descriptor"]["add_chg_spin_ebd"] is True, name
            assert preset["descriptor"]["default_chg_spin"] == [0.0, 1.0], name
        else:
            for key in ("add_chg_spin_ebd", "default_chg_spin"):
                assert key not in preset["descriptor"], (name, key)
        if name.endswith("-v20261111"):
            assert preset["fitting_net"]["vacuum_ref"] is True, name
        else:
            assert "vacuum_ref" not in preset["fitting_net"], name


def test_periodic_table_matches_econf_type_map() -> None:
    from deepmd.dpmodel.elements.configuration import (
        type_map,
    )

    assert list(PERIODIC_TABLE) == type_map


@pytest.mark.parametrize("family", ["dpa4", "dpa4c"])
@pytest.mark.parametrize("shared_type_map", [False, True])
def test_multi_task_preset_passes_shared_param_preprocessing(
    family: str, shared_type_map: bool
) -> None:
    """The expansion runs before multi-task preprocessing and argument check."""
    model = {
        "preset": f"{family}-nano-v20260911",
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"type": family, "rcut": 6.0},
        },
        "model_dict": {
            "water_1": {
                "type_map": "type_map",
                "descriptor": "descriptor",
                "fitting_net": {"seed": 1},
            },
            "water_2": {
                "type_map": "type_map",
                "descriptor": "descriptor",
                "fitting_net": {"seed": 2},
            },
        },
    }
    if not shared_type_map:
        del model["shared_dict"]["type_map"]
        for branch in model["model_dict"].values():
            del branch["type_map"]
    processed, shared_links = preprocess_shared_params(expand_model_preset(model))
    assert set(shared_links) == {"descriptor"}
    nano = get_model_preset(model["preset"])
    for branch in processed["model_dict"].values():
        assert branch.get("type", "standard") == nano.get("type", "standard")
        assert branch["type_map"] == (
            ["O", "H"] if shared_type_map else list(PERIODIC_TABLE)
        )
        assert branch["descriptor"] == nano["descriptor"]
        assert branch["fitting_net"]["neuron"] == nano["fitting_net"]["neuron"]
    config = {
        "model": processed,
        "loss_dict": {"water_1": {"type": "ener"}, "water_2": {"type": "ener"}},
        "training": {
            "model_prob": {"water_1": 0.5, "water_2": 0.5},
            "data_dict": {
                "water_1": {"training_data": {"systems": ["fake"]}},
                "water_2": {"training_data": {"systems": ["fake"]}},
            },
            "numb_steps": 10,
        },
    }
    normalized = normalize(config, multi_task=True)
    assert set(normalized["model"]["model_dict"]) == {"water_1", "water_2"}


@pytest.mark.parametrize(
    ("type_map", "valid"),
    [
        (["O", "H"], True),
        ("other_type_map", True),
        (["H", "O"], False),
        (["O", "C"], False),
        (None, False),
    ],
)
def test_multi_task_checks_resolved_type_maps(
    type_map: list[str] | str | None, valid: bool
) -> None:
    model = {
        "shared_dict": {"type_map": ["O", "H"], "other_type_map": ["O", "H"]},
        "model_dict": {
            "a": {"type_map": "type_map"},
            "b": {"type_map": type_map} if type_map is not None else {},
        },
    }
    if valid:
        processed, _ = preprocess_shared_params(model)
        for branch in processed["model_dict"].values():
            assert branch["type_map"] == ["O", "H"]
    else:
        with pytest.raises(ValueError, match="same type_map"):
            preprocess_shared_params(model)


def test_multi_task_top_level_regions_are_branch_defaults() -> None:
    model = {
        "preset": "dpa4-nano-v20260911",
        "descriptor": {"rcut": 7.0},
        "fitting_net": {"seed": 3},
        "shared_dict": {"type_map": ["O", "H"]},
        "model_dict": {
            "water_1": {"type_map": "type_map"},
            "water_2": {
                "preset": "dpa4-mini-v20260911",
                "type_map": "type_map",
                "descriptor": {"rcut": 5.0},
            },
        },
    }
    expanded = expand_model_preset(model)
    water_1 = expanded["model_dict"]["water_1"]
    assert water_1["descriptor"]["rcut"] == 7.0
    assert water_1["descriptor"]["lmax"] == 1
    nano = get_model_preset("dpa4-nano-v20260911")
    assert water_1["fitting_net"] == {**nano["fitting_net"], "seed": 3}
    # A branch entry replaces the top-level default as a whole.
    water_2 = expanded["model_dict"]["water_2"]
    assert water_2["descriptor"]["rcut"] == 5.0
    assert water_2["descriptor"]["lmax"] == 2
    assert water_2["fitting_net"]["seed"] == 3
    # Preset expansion consumes model defaults before shared parameters resolve.
    assert "descriptor" not in expanded
    assert "preset" not in expanded
    processed, _ = preprocess_shared_params(expanded)
    assert "descriptor" not in processed


def test_shared_dict_entries_take_the_top_level_preset_as_base() -> None:
    model = {
        "preset": "dpa4-nano-v20260911",
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"use_amp": True, "seed": 42},
            "shared_fit": {"dim_case_embd": 2, "seed": 42},
            "unreferenced": {"rcut": 5.0},
        },
        "model_dict": {
            "water_1": {
                "type_map": "type_map",
                "descriptor": "descriptor:1",
                "fitting_net": "shared_fit",
            },
            "water_2": {
                "preset": "dpa4-mini-v20260911",
                "type_map": "type_map",
                "descriptor": "descriptor",
            },
        },
    }
    expanded = expand_model_preset(model)
    nano = get_model_preset("dpa4-nano-v20260911")
    shared = expanded["shared_dict"]
    # Referenced entries: preset region plus the run-specific keys; a shared
    # level suffix in the reference does not change the entry it names.
    assert shared["descriptor"] == {**nano["descriptor"], "use_amp": True, "seed": 42}
    assert shared["shared_fit"] == {
        **nano["fitting_net"],
        "dim_case_embd": 2,
        "seed": 42,
    }
    # Entries nobody references and the type map are left as written.
    assert shared["unreferenced"] == {"rcut": 5.0}
    assert shared["type_map"] == ["O", "H"]
    # A branch-level preset shapes only that branch's own regions.
    water_2 = expanded["model_dict"]["water_2"]
    assert water_2["descriptor"] == "descriptor"
    assert water_2["fitting_net"]["neuron"] == [0]
    # Without a top-level preset the shared dictionary is untouched.
    branch_only = {
        "shared_dict": {"type_map": ["O"], "descriptor": {"rcut": 5.0}},
        "model_dict": {
            "a": {
                "preset": "dpa4-nano-v20260911",
                "type_map": "type_map",
                "descriptor": "descriptor",
            }
        },
    }
    assert expand_model_preset(branch_only)["shared_dict"] == branch_only["shared_dict"]


def test_explicit_alias_replaces_the_preset_canonical_key() -> None:
    """A legacy key alias for a preset-defined key overrides it in place,
    instead of sitting next to it and failing the strict argument check.
    """
    model = expand_model_preset(
        {
            "preset": "dpa4-nano-v20260911",
            "type_map": ["O", "H"],
            "descriptor": {"so2_layers": 5},
        }
    )
    assert model["descriptor"]["mixing_layers"] == 5
    assert "so2_layers" not in model["descriptor"]
    _normalize_model(model)


def test_shared_dict_role_is_recognised_through_a_branch_default() -> None:
    """A `descriptor`/`fitting_net` reference inherited by a branch only
    through the top-level default must still be recognised as referenced.
    """
    nano = get_model_preset("dpa4-nano-v20260911")
    model = {
        "preset": "dpa4-nano-v20260911",
        "descriptor": "desc",
        "shared_dict": {"type_map": ["O", "H"], "desc": {"seed": 42}},
        "model_dict": {"water_1": {"type_map": "type_map"}},
    }
    expanded = expand_model_preset(model)
    assert expanded["shared_dict"]["desc"] == {**nano["descriptor"], "seed": 42}
    assert expanded["model_dict"]["water_1"]["descriptor"] == "desc"


def test_multi_task_shared_settings_match_inline_entries() -> None:
    """A branch that names a shared `spin` or `preset_out_bias` entry is
    processed as the branch that writes the entry out.
    """
    spin = {"scheme": "native", "use_spin": ["O"]}
    bias = {"energy": "omat24"}

    def preprocess(spin_entry: dict | str, bias_entry: dict | str) -> tuple[dict, dict]:
        plain = {
            "descriptor": "descriptor",
            "fitting_net": {"seed": 1},
            "preset_out_bias": bias_entry,
        }
        magnetic = {**plain, "spin": spin_entry}
        model = {
            "preset": "dpa4-nano-v20260911",
            "type_map": ["O", "H"],
            "shared_dict": {"descriptor": {"rcut": 6.0}, "spin": spin, "bias": bias},
            "model_dict": {"a": magnetic, "b": magnetic, "c": plain},
        }
        return preprocess_shared_params(expand_model_preset(copy.deepcopy(model)))

    def normalized_branches(model: dict) -> dict:
        tasks = list(model["model_dict"])
        config = {
            "model": model,
            "loss_dict": {task: {} for task in tasks},
            "training": {
                "data_dict": {
                    task: {"training_data": {"systems": ["fake"]}} for task in tasks
                },
                "numb_steps": 10,
            },
        }
        config = update_deepmd_input(config, warning=False)
        return normalize(config, multi_task=True)["model"]["model_dict"]

    shared, shared_links = preprocess("spin", "bias")
    inline, _ = preprocess(spin, bias)
    # Only the networks are linked; every branch owns a copy of a setting.
    assert set(shared_links) == {"descriptor"}
    branches = shared["model_dict"]
    assert branches["a"]["spin"] == branches["b"]["spin"] == spin
    assert branches["a"]["spin"] is not branches["b"]["spin"]
    assert "spin" not in branches["c"]
    assert branches["c"]["preset_out_bias"] == bias
    assert normalized_branches(shared) == normalized_branches(inline)


def test_update_deepmd_input_expands_presets() -> None:
    jdata = {
        "model": {"preset": "dpa4c-mini-v20260911"},
        "training": copy.deepcopy(TRAINING),
    }
    out = update_deepmd_input(jdata, warning=False)
    assert "preset" not in out["model"]
    assert out["model"]["descriptor"]["channels"] == 32
    assert out["model"]["fitting_net"]["neuron"] == [192, 192, 192]


def test_multi_task_bridging_overrides() -> None:
    """Each task can override or disable the model-wide bridging method."""
    shared = {"type_map": "type_map", "descriptor": "descriptor"}
    model = {
        "preset": "dpa4c-neo-v20261111",
        "bridging_method": "nlh",
        "shared_dict": {"type_map": ["O", "H"], "descriptor": {"seed": 1}},
        "model_dict": {
            "default": shared,
            "none": {**shared, "bridging_method": "none"},
            "zbl": {**shared, "bridging_method": "zbl"},
        },
    }
    expanded = expand_model_preset(model)
    assert "bridging_method" not in expanded
    processed, shared_links = preprocess_shared_params(expanded)
    assert set(shared_links) == {"descriptor"}
    config = {
        "model": processed,
        "loss_dict": {key: {"type": "ener"} for key in processed["model_dict"]},
        "training": {
            "model_prob": dict.fromkeys(processed["model_dict"], 1.0 / 3.0),
            "data_dict": {
                key: {"training_data": TRAINING["training_data"]}
                for key in processed["model_dict"]
            },
            "numb_steps": 10,
        },
    }
    normalized = normalize(config, multi_task=True)["model"]["model_dict"]
    for key, method in (("default", "nlh"), ("none", "none"), ("zbl", "zbl")):
        assert expanded["model_dict"][key]["bridging_method"] == method
        assert normalized[key]["bridging_method"] == method
