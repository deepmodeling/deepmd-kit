# SPDX-License-Identifier: LGPL-3.0-or-later
"""Short-range bridge expansion, exclusions and saved input semantics."""

import copy

import pytest
from dargs.dargs import (
    ArgumentKeyError,
)

from deepmd.config.branches import (
    resolve_task,
)
from deepmd.config.bridging import (
    expand_bridging_method,
    resolve_bridging_options,
)
from deepmd.config.compat import (
    drop_retired_window_options,
    migrate_training_input,
)
from deepmd.config.factory import (
    get_model,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.config.presets import (
    resolve_model_input,
)
from deepmd.dpmodel.neighbor.short_range import (
    drop_retired_descriptor_options,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.workflow import (
    resolve_training,
)


def _flag_config() -> dict:
    return {
        "type": "dpa4",
        "type_map": ["Ni", "O"],
        "descriptor": {"type": "dpa4", "rcut": 4.0, "sel": 8},
        "fitting_net": {"type": "dpa4_ener", "neuron": [8, 8]},
        "bridging_method": "ZBL",
        "bridging_truncation": 1.05,
        "bridging_clamp": 0.7,
        "bridging_support": 2,
    }


@pytest.mark.parametrize("method", [None, "None", ""])
def test_inactive_flag_returns_config_unchanged(method: str | None) -> None:
    data = _flag_config()
    if method is None:
        del data["bridging_method"]
    else:
        data["bridging_method"] = method
    assert expand_bridging_method(data) is data


def test_bridge_expansion_assigns_each_option_to_its_owner() -> None:
    data = _flag_config()
    data.update(
        spin={"scheme": "native", "use_spin": [True, False]},
        pair_exclude_types=[[0, 0]],
        atom_exclude_types=[1],
        data_stat_nbatch=13,
        data_stat_protect=1e-3,
        info={"observed_type": ["Ni"]},
        long_range={"type": "les"},
        model_branch_alias=["NiO"],
        finetune_head="source",
        task="target",
        preset_out_bias={"energy": [None, 1.0]},
    )
    data["descriptor"]["exclude_types"] = [[0, 1]]
    original = copy.deepcopy(data)
    out = expand_bridging_method(data)
    assert data == original
    assert out["type"] == "linear_ener"
    assert out["weights"] == "sum"
    assert out["type_map"] == ["Ni", "O"]
    learned, inner = out["models"]
    assert out["type_map"] == learned["type_map"]
    assert out["type_map"] is not learned["type_map"]
    for key in (
        "spin",
        "pair_exclude_types",
        "atom_exclude_types",
        "data_stat_nbatch",
        "info",
        "model_branch_alias",
        "finetune_head",
        "task",
    ):
        assert out[key] == data[key]
        assert key not in learned
    for key in (
        "descriptor",
        "fitting_net",
        "long_range",
        "data_stat_protect",
        "preset_out_bias",
    ):
        assert learned[key] == data[key]
        assert key not in out
    assert learned["type"] == "dpa4"
    assert inner == {
        "type": "inner_potential",
        "mode": "ZBL",
        "truncation": 1.05,
        "clamp": 0.7,
        "support": 2,
    }
    assert not any(key.startswith("bridging_") for key in (*out, *learned))


def _training_input(model: dict) -> dict:
    return {
        "model": model,
        "training": {"numb_steps": 1, "training_data": {"systems": "dataset"}},
    }


@pytest.mark.parametrize("preset", ["dpa4.5-nano-v20261111", "dpa4c-nano-v20261111"])
def test_bridge_defaults_do_not_filter_training_frames(preset: str) -> None:
    config = _training_input({"preset": preset, "bridging_method": "ZBL"})
    config["model"], _ = resolve_model_input(config["model"])
    data = normalize(config)
    expanded = expand_bridging_method(data["model"])
    assert data["training"]["training_data"]["min_pair_dist"] == 0.0
    assert resolve_bridging_options(expanded["models"][1]) == {
        "truncation": 1.1,
        "clamp": 0.75,
        "support": 3,
    }


def test_a_null_clamp_leaves_the_learned_part_unclamped() -> None:
    data = _flag_config()
    data["bridging_clamp"] = None
    inner = expand_bridging_method(data)["models"][1]
    assert resolve_bridging_options(inner)["clamp"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("support", True),
        ("truncation", True),
        ("truncation", float("inf")),
        ("clamp", 1),
    ],
)
def test_contact_parameters_before_conversion(field: str, value: float) -> None:
    concise = _flag_config()
    explicit = expand_bridging_method(concise)
    concise[f"bridging_{field}"] = value
    explicit["models"][1][field] = value
    for model in (concise, explicit):
        with pytest.raises(ValueError, match=field):
            normalize(_training_input(model))
        with pytest.raises(ValueError, match=field):
            get_model(model)


def test_property_contacts_require_a_contact_descriptor() -> None:
    config = {
        "type_map": ["Ni", "O"],
        "descriptor": {"type": "se_e2_a", "sel": [4, 4]},
        "fitting_net": {"type": "property", "property_name": "gap", "task_dim": 1},
        "bridging_method": "ZBL",
    }
    with pytest.raises(NotImplementedError, match="descriptor"):
        normalize(_training_input(config))


@pytest.mark.parametrize(
    "window",
    [
        {
            "inner_clamp_f_inner": None,
            "inner_clamp_f_outer": None,
            "inner_clamp_scale": "covalent",
        },
        {"inner_clamp_r_inner": None, "inner_clamp_r_outer": None},
    ],
)
def test_a_descriptor_record_drops_the_retired_window(window: dict) -> None:
    config = {"rcut": 4.0, **window}
    drop_retired_descriptor_options(config)
    assert config == {"rcut": 4.0}


@pytest.mark.parametrize("setting", ["inner_clamp_f_inner", "inner_clamp_r_inner"])
def test_active_descriptor_window_requires_retraining(setting: str) -> None:
    config = {setting: 0.0}
    with pytest.raises(ValueError, match="requires retraining"):
        drop_retired_descriptor_options(config)
    assert config == {setting: 0.0}


_RETIRED_MODEL_WINDOW = {
    "bridging_fraction_inner": 0.26,
    "bridging_fraction_outer": 0.8,
    "bridging_r_inner": None,
    "bridging_r_outer": None,
}


def test_retired_windows_only_matter_for_active_bridges() -> None:
    model = {**_flag_config(), **_RETIRED_MODEL_WINDOW}
    config = _training_input(model)
    with pytest.raises(ArgumentKeyError, match="bridging_fraction_inner"):
        normalize(migrate_training_input(config, warning=False))
    plain = _training_input({**model, "bridging_method": "none"})
    result = normalize(migrate_training_input(plain, warning=False))
    assert _RETIRED_MODEL_WINDOW.keys().isdisjoint(result["model"])


def test_every_branch_of_a_multi_task_section_is_filtered_on_its_own() -> None:
    plain = {"type": "dpa4", "bridging_method": "None", **_RETIRED_MODEL_WINDOW}
    bridged = {**_flag_config(), **_RETIRED_MODEL_WINDOW}
    config = {"model_dict": {"a": plain, "b": bridged}}
    original = copy.deepcopy(config)
    branches = drop_retired_window_options(config)["model_dict"]
    assert branches["a"] == {"type": "dpa4", "bridging_method": "None"}
    assert branches["b"] == original["model_dict"]["b"]
    assert config == original


@pytest.mark.parametrize("bridged", [False, True])
def test_retired_windows_in_compositions(bridged: bool) -> None:
    plain = {"type": "dpa4", "bridging_method": "None"}
    sibling = {"type": "inner_potential", "mode": "ZBL"} if bridged else plain
    child = {**plain, **_RETIRED_MODEL_WINDOW}
    composition = {"type": "linear_ener", "models": [child, sibling]}
    original = copy.deepcopy(composition)
    out = drop_retired_window_options(composition)
    assert out["models"] == [child if bridged else plain, sibling]
    assert composition == original


def test_explicit_bridge_task_settings() -> None:
    """The task chooses the sampling budget and source before learning starts."""
    model = expand_bridging_method(_flag_config())
    model["models"].reverse()
    child = model["models"][1]
    child.update(
        data_stat_nbatch=20, model_branch_alias=["alias"], finetune_head="source"
    )
    config = {
        "model": {"model_dict": {"task": model}},
        "training": {
            "numb_steps": 1,
            "data_dict": {"task": {"training_data": {"systems": "dataset"}}},
        },
    }
    normalized = normalize(config, multi_task=True)
    tasks = normalized["model"]["model_dict"]
    assert resolve_task(tasks, "alias").name == "task"
    assert tasks["task"]["data_stat_nbatch"] == 20
    assert tasks["task"]["finetune_head"] == "source"
    assert normalize(normalized, multi_task=True) == normalized
    source = TrainingSource("", "restart", {"model_dict": tasks}, {})
    child.update(data_stat_nbatch=17, model_branch_alias=["target"])
    config["learning_rate"] = {"start_lr": 1e-3}
    restarted = resolve_training(copy.deepcopy(config), source)[0]["model"][
        "model_dict"
    ]
    assert resolve_task(restarted, "target").name == "task"
    assert restarted["task"]["data_stat_nbatch"] == 17
    model["data_stat_nbatch"] = 10
    with pytest.raises(ValueError, match=r"models\[1\]\.data_stat_nbatch"):
        normalize(config, multi_task=True)
    del model["data_stat_nbatch"]
    model["finetune_head"] = "other"
    with pytest.raises(ValueError, match=r"models\[1\]\.finetune_head"):
        normalize(config, multi_task=True)


@pytest.mark.parametrize(
    "model_type",
    [
        "linear_ener",  # composition types must spell inner_potential directly
        "frozen",  # unrelated model type
    ],
)
def test_unsupported_model_type_raises(model_type: str) -> None:
    data = _flag_config()
    data["type"] = model_type
    with pytest.raises(ValueError, match="linear_ener"):
        expand_bridging_method(data)


def test_property_contacts_validate_the_method() -> None:
    config = _flag_config()
    config["fitting_net"] = {"type": "property"}
    config["bridging_method"] = "ZLB"
    with pytest.raises(ValueError, match="ZLB"):
        expand_bridging_method(config)
