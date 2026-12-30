# SPDX-License-Identifier: LGPL-3.0-or-later
"""JSON Schema validation of input files before preset expansion."""

import copy
import json
from typing import (
    Any,
)

import pytest
from dargs.dargs import (
    ArgumentKeyError,
)
from jsonschema import (
    Draft202012Validator,
)

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.presets import (
    MODEL_PRESETS,
)
from deepmd.utils.argcheck import (
    gen_json_schema,
    normalize,
)


@pytest.fixture(scope="module")
def validators() -> dict[bool, Draft202012Validator]:
    result = {}
    for multi_task in (False, True):
        schema = json.loads(gen_json_schema(multi_task=multi_task))
        Draft202012Validator.check_schema(schema)
        result[multi_task] = Draft202012Validator(schema)
    return result


def _input(model: dict[str, Any], multi_task: bool = False) -> dict[str, Any]:
    training = {"training_data": {"systems": ["dummy"]}, "numb_steps": 10}
    if multi_task:
        training = {
            "data_dict": {"a": {"training_data": {"systems": ["dummy"]}}},
            "numb_steps": 10,
        }
    return {"model": model, "training": training}


def _assert_valid(validator: Draft202012Validator, data: dict[str, Any]) -> None:
    errors = list(validator.iter_errors(data))
    assert not errors, [(list(error.path), error.message) for error in errors]


@pytest.mark.parametrize("multi_task", [False, True])
def test_training_group_schema(
    validators: dict[bool, Draft202012Validator], multi_task: bool
) -> None:
    model = {"preset": "dpa4-nano-v20260911"}
    if multi_task:
        model = {"model_dict": {"a": model}}
    data = _input(model, multi_task)
    task = data["training"]["data_dict"]["a"] if multi_task else data["training"]
    task["training_data"] = [
        {"systems": "first.lmdb", "prob": 0.6},
        {"systems": ["second.lmdb", "third.lmdb"], "prob": 0.4},
    ]
    _assert_valid(validators[multi_task], data)

    task["training_data"][1]["batch_size"] = False
    assert not validators[multi_task].is_valid(data)
    task["training_data"] = []
    assert not validators[multi_task].is_valid(data)


def test_preset_user_example(validators: dict[bool, Draft202012Validator]) -> None:
    data = _input(
        {
            "preset": "dpa4-ultra-v20260911",
            "descriptor": {"use_amp": True, "seed": 42},
            "fitting_net": {"seed": 42},
            "bridging_method": "ZBL",
            "bridging_clamp": 0.9,
            "_comment": "that's all",
        }
    )
    data["learning_rate"] = {
        "type": "cosine",
        "start_lr": 1.2e-4,
        "stop_lr": 1e-6,
        "warmup_ratio": 0.003,
        "warmup_start_factor": 0.2,
    }
    normalized = normalize(update_deepmd_input(copy.deepcopy(data), warning=False))
    assert normalized["model"]["descriptor"]["type"] == "dpa4"
    _assert_valid(validators[False], data)


@pytest.mark.parametrize("name", sorted(MODEL_PRESETS))
def test_every_preset_allows_partial_overrides(
    validators: dict[bool, Draft202012Validator], name: str
) -> None:
    for model in (
        {"preset": name},
        {
            "preset": name.upper(),
            "descriptor": {"use_amp": True, "seed": 42},
            "fitting_net": {"seed": 42},
        },
    ):
        _assert_valid(validators[False], _input(model))


@pytest.mark.parametrize(
    "overrides",
    [
        {"preset": "dpa4-unknown-v20260911"},
        {"preset": "dpa4-nano-v20260911\n"},
        {"preset": 42},
        {"descriptor": {"seed": "forty-two"}},
        {"descriptor": {"use_amp": "true"}},
        {"descriptor": {"type": "unknown"}},
        {"fitting_net": {"seed": "forty-two"}},
        {"fitting_net": {"neuron": "wide"}},
        {"fitting_net": {"type": "unknown"}},
        {
            "type": "standard",
            "fitting_net": {
                "type": "property",
                "property_name": "charge",
                "task_dim": "four",
            },
        },
        {"bridging_clamp": "true"},
        {"type": "unknown"},
        {"type": "frozen"},
        {"spin": {"scheme": "native"}},
    ],
)
def test_presets_preserve_field_validation(
    validators: dict[bool, Draft202012Validator], overrides: dict[str, Any]
) -> None:
    model = {"preset": "dpa4-nano-v20260911", **overrides}
    assert not validators[False].is_valid(_input(model))


@pytest.mark.parametrize(
    "model_type,fitting",
    [
        ("SeZM", {"type": "dpa4_ener", "seed": 4}),
        ("dpa4", {"type": "property", "property_name": "gap", "task_dim": 1}),
        ("standard", {"type": "property", "property_name": "charge", "task_dim": 4}),
    ],
)
def test_explicit_types_and_aliases(
    validators: dict[bool, Draft202012Validator],
    model_type: str,
    fitting: dict[str, Any],
) -> None:
    data = _input(
        {
            "preset": "dpa4-nano-v20260911",
            "type": model_type,
            "descriptor": {"type": "SeZM", "so2_layers": 3},
            "fitting_net": fitting,
        }
    )
    _assert_valid(validators[False], data)
    normalized = normalize(update_deepmd_input(data, warning=False))
    assert normalized["model"]["fitting_net"]["type"] == fitting["type"]


def test_plain_models_keep_required_fields(
    validators: dict[bool, Draft202012Validator],
) -> None:
    model = {
        "type_map": ["O"],
        "descriptor": {"type": "se_e2_a", "sel": [10]},
        "fitting_net": {"neuron": [4]},
    }
    _assert_valid(validators[False], _input(model))
    del model["descriptor"]["type"]
    assert not validators[False].is_valid(_input(model))


def test_multi_task_preset_inheritance(
    validators: dict[bool, Draft202012Validator],
) -> None:
    model = {
        "preset": "DPA4-Nano-v20260911",
        "descriptor": {"use_amp": True},
        "fitting_net": {"seed": 42},
        "model_dict": {
            "a": {},
            "b": {"preset": "dpa4c-mini-v20260911", "descriptor": {"seed": 42}},
        },
    }
    _assert_valid(validators[True], _input(model, multi_task=True))
    model["model_dict"]["b"]["descriptor"]["seed"] = "forty-two"
    assert not validators[True].is_valid(_input(model, multi_task=True))


def test_multi_task_branch_preset_and_shared_references(
    validators: dict[bool, Draft202012Validator],
) -> None:
    model = {
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"type": "dpa4", "use_amp": True},
            "spin": {"scheme": "native", "use_spin": ["O"]},
            "bias": {"energy": {"O": -430.1, "H": -13.6}},
        },
        "model_dict": {
            "a": {
                "preset": "dpa4-nano-v20260911",
                "type_map": "type_map",
                "descriptor": "descriptor:1",
                "fitting_net": {"seed": 42},
                "spin": "spin",
                "preset_out_bias": "bias",
            }
        },
    }
    _assert_valid(validators[True], _input(model, multi_task=True))
    model["preset"] = "dpa4-mini-v20260911"
    _assert_valid(validators[True], _input(model, multi_task=True))
    model["model_dict"]["a"]["preset"] = "unknown"
    assert not validators[True].is_valid(_input(model, multi_task=True))


@pytest.mark.parametrize("descriptor", ["dpa4", "dpa4c"])
@pytest.mark.parametrize("scheme", ["native:soc", "native:nonsoc"])
def test_native_mode_has_one_public_configuration_entry(
    validators: dict[bool, Draft202012Validator], descriptor: str, scheme: str
) -> None:
    data = _input(
        {
            "type_map": ["Fe"],
            "descriptor": {"type": descriptor},
            "fitting_net": {"type": "ener"},
            "spin": {"scheme": scheme, "use_spin": [True]},
        }
    )
    _assert_valid(validators[False], data)
    normalized = normalize(data)
    assert normalized["model"]["spin"]["scheme"] == scheme
    assert "spin_mode" not in normalized["model"]["descriptor"]
    data["model"]["descriptor"]["spin_mode"] = "exchange"
    with pytest.raises(ArgumentKeyError, match="spin_mode"):
        normalize(data)
