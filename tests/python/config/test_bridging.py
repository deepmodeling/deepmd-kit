# SPDX-License-Identifier: LGPL-3.0-or-later
"""Short-range bridge expansion, exclusions and saved input semantics."""

import copy

import pytest
from dargs.dargs import (
    ArgumentKeyError,
)

from deepmd.config.bridging import (
    drop_retired_window_options,
    expand_bridging_method,
    resolve_bridging_options,
    route_canonical_learned_options,
)
from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.data.fields import (
    min_pair_dist_requirement,
)
from deepmd.dpmodel.neighbor.short_range import (
    drop_retired_descriptor_options,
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
        data_stat_protect=1e-3,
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
    for key in ("spin", "pair_exclude_types", "atom_exclude_types"):
        assert out[key] == data[key]
        assert key not in learned
    for key in ("descriptor", "fitting_net", "data_stat_protect", "preset_out_bias"):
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
    data = normalize(update_deepmd_input(config, warning=False))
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
        normalize(update_deepmd_input(config, warning=False))
    plain = _training_input({**model, "bridging_method": "none"})
    result = normalize(update_deepmd_input(plain, warning=False))
    assert _RETIRED_MODEL_WINDOW.keys().isdisjoint(result["model"])


def test_every_branch_of_a_multi_task_section_is_filtered_on_its_own() -> None:
    plain = {"type": "dpa4", "bridging_method": "None", **_RETIRED_MODEL_WINDOW}
    bridged = {**_flag_config(), **_RETIRED_MODEL_WINDOW}
    out = drop_retired_window_options({"model_dict": {"a": plain, "b": bridged}})
    assert not set(_RETIRED_MODEL_WINDOW) & set(out["model_dict"]["a"])
    assert out["model_dict"]["b"] is bridged
    assert plain["bridging_fraction_inner"] == 0.26


def test_the_children_of_an_unbridged_composition_are_filtered() -> None:
    child = {"type": "dpa4", "bridging_method": "None", **_RETIRED_MODEL_WINDOW}
    sibling = {"type": "dpa4", "bridging_method": "None"}
    composition = {"type": "linear_ener", "models": [child, sibling]}
    out = drop_retired_window_options(composition)
    assert not set(_RETIRED_MODEL_WINDOW) & set(out["models"][0])
    assert out["models"][1] == sibling
    assert child["bridging_fraction_inner"] == 0.26


def test_the_children_of_a_bridged_composition_are_left_for_the_argument_check() -> (
    None
):
    learned = {"type": "dpa4", "bridging_method": "None", **_RETIRED_MODEL_WINDOW}
    inner = {"type": "inner_potential", "mode": "ZBL"}
    composition = {"type": "linear_ener", "models": [learned, inner]}
    assert drop_retired_window_options(composition) == composition


def test_routing_covers_the_argcheck_schema() -> None:
    """An option must have the same owner in both forms of a bridged model."""
    from deepmd.config.arguments.model import (
        model_args,
        sezm_model_args,
        standard_model_args,
    )
    from deepmd.config.bridging import (
        _COMPOSITION_KEYS,
        _LEARNED_CHILD_KEYS,
        BRIDGING_OPTIONS,
    )

    schema_keys = {"type"}
    schema_keys |= set(model_args(exclude_hybrid=True).sub_fields)
    schema_keys |= set(standard_model_args().sub_fields)
    schema_keys |= set(sezm_model_args().sub_fields)

    routing = [
        set(_COMPOSITION_KEYS),
        set(BRIDGING_OPTIONS),
        set(_LEARNED_CHILD_KEYS),
    ]
    routed = set().union(*routing)
    assert sum(len(s) for s in routing) == len(routed), (
        "a key is routed to more than one destination"
    )
    assert schema_keys == routed, (
        f"unrouted argcheck keys: {sorted(schema_keys - routed)}; "
        f"routed keys absent from the schema: {sorted(routed - schema_keys)}. "
        "Decide the routing in deepmd.config.bridging and update the "
        "corresponding tuple."
    )


def test_descriptor_exclusions_leave_the_analytical_term_active() -> None:
    data = _flag_config()
    data["descriptor"]["exclude_types"] = [[0, 1]]
    out = expand_bridging_method(data)
    assert out["pair_exclude_types"] == []
    assert out["models"][0]["descriptor"]["exclude_types"] == [[0, 1]]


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


def test_composition_resolves_only_unambiguous_learned_settings() -> None:
    """Model defaults may appear on either level after input normalization."""
    composition = {
        "type": "linear_ener",
        "type_map": ["Ni", "O"],
        "data_stat_protect": 0.123,
        "data_stat_nbatch": 10,
        "preset_out_bias": {"energy": [1.0, 2.0]},
    }
    learned = {"data_stat_protect": 0.01, "data_stat_nbatch": 20}
    route_canonical_learned_options(composition, learned)
    assert learned["data_stat_protect"] == 0.123
    assert learned["data_stat_nbatch"] == 20
    assert learned["preset_out_bias"] == {"energy": [1.0, 2.0]}
    assert learned["preset_out_bias"] is not composition["preset_out_bias"]
    assert "type_map" not in learned
    route_canonical_learned_options(composition, learned)
    learned["data_stat_protect"] = 0.456
    with pytest.raises(ValueError, match="data_stat_protect"):
        route_canonical_learned_options(composition, learned)


def test_min_pair_dist_is_a_distance_in_angstrom() -> None:
    assert min_pair_dist_requirement(0.0) is None
    requirement = min_pair_dist_requirement(0.5)
    assert requirement is not None
    assert requirement.key == "pair_margin"
    assert requirement.default == 0.5
    assert requirement.source_policy == "derived"
