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
    ArgumentValueError,
)
from jsonschema import (
    Draft202012Validator,
)

from deepmd.cli.doc import (
    gen_json_schema,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.train.session.input import (
    normalize,
)
from deepmd.train.session.workflow import (
    resolve_training,
)

pytestmark = pytest.mark.cpu_ci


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
            "data_dict": {
                key: {"training_data": {"systems": ["dummy"]}}
                for key in model["model_dict"]
            },
            "numb_steps": 10,
        }
    return {"model": model, "training": training, "learning_rate": {"start_lr": 1e-3}}


def _assert_valid(validator: Draft202012Validator, data: dict[str, Any]) -> None:
    errors = list(validator.iter_errors(data))
    assert not errors, [(list(error.path), error.message) for error in errors]


@pytest.mark.parametrize("multi_task", [False, True])
def test_budget_schema(
    validators: dict[bool, Draft202012Validator], multi_task: bool
) -> None:
    model = {"preset": "dpa4.5-nano-v20261111"}
    if multi_task:
        model = {"model_dict": {"a": model}}
    data = _input(model, multi_task)
    training = data["training"]
    training["numb_steps"] = 0
    for invalid in (True, 2):
        training["acc_freq"] = invalid
        assert not validators[multi_task].is_valid(data)
        with pytest.raises(ArgumentValueError, match="acc_freq"):
            resolve_training(data)
    training["acc_freq"] = 1
    assert resolve_training(data)[0]["training"]["acc_freq"] == 1
    for invalid in (-1, 2, 3, 4, True):
        training["zero_stage"] = invalid
        assert not validators[multi_task].is_valid(data)
    training["zero_stage"] = 1
    _assert_valid(validators[multi_task], data)
    if multi_task:
        training["model_prob"] = {"a": False}
        assert not validators[multi_task].is_valid(data)
        del training["model_prob"]
    del training["numb_steps"]
    validator = validators[multi_task]
    assert not validator.is_valid(data)
    training.update(num_steps=0, stop_batch=0)
    if multi_task:
        training["num_epoch_dict"] = {}
    _assert_valid(validator, data)
    key = "num_epoch_dict" if multi_task else "numb_epoch"
    training[key] = {"a": 1} if multi_task else 1
    assert not validator.is_valid(data)
    del training["stop_batch"], training["num_steps"]
    if multi_task:
        training["model_prob"] = {"a": 1}
        assert not validator.is_valid(data)
        training["model_prob"] = {}
    else:
        training["num_epochs"] = 1
    _assert_valid(validator, data)
    for value in (0, [1], True):
        training[key] = {"a": value} if multi_task else value
        assert not validators[multi_task].is_valid(data)
    training[key] = {"a": 0.5} if multi_task else 0.5
    _assert_valid(validators[multi_task], data)


@pytest.mark.parametrize("multi_task", [False, True])
def test_training_group_schema(
    validators: dict[bool, Draft202012Validator], multi_task: bool
) -> None:
    model = {"preset": "dpa4.5-nano-v20261111"}
    if multi_task:
        model = {"model_dict": {"a": model}}
    data = _input(model, multi_task)
    task = data["training"]["data_dict"]["a"] if multi_task else data["training"]
    task["training_data"] = [
        {"systems": "first.lmdb", "prob": 0.6},
        {"systems": ["second.lmdb", "third.lmdb"], "prob": 0.4},
    ]
    _assert_valid(validators[multi_task], data)
    task["batch_size"] = 2
    assert not validators[multi_task].is_valid(data)
    with pytest.raises(ArgumentKeyError, match="batch_size"):
        resolve_training(copy.deepcopy(data))
    del task["batch_size"]

    group = task["training_data"][1]
    task["validation_data"] = {"systems": ["first.lmdb", "second.lmdb"]}
    for section, index in ((group, 1), (task["validation_data"], 0)):
        for value in (False, True, [], [1, True]):
            section["batch_size"] = value
            assert not validators[multi_task].is_valid(data)
            with pytest.raises(ValueError, match=rf"Data group {index} batch_size"):
                resolve_training(copy.deepcopy(data))
        section["batch_size"] = [1, 2]
        _assert_valid(validators[multi_task], data)
    for field in ("min_pair_dist", "prob"):
        group[field] = True
        assert not validators[multi_task].is_valid(data)
        with pytest.raises(ValueError, match=rf"Data group 1 {field}"):
            resolve_training(copy.deepcopy(data))
        del group[field]
    task["training_data"] = []
    assert not validators[multi_task].is_valid(data)


def test_model_rejects_external_references(
    validators: dict[bool, Draft202012Validator],
) -> None:
    data = _input({"type": "frozen", "model_file": "model.pt"})
    assert not validators[False].is_valid(data)
    with pytest.raises(ArgumentValueError, match="frozen"):
        normalize(data)


def test_training_sections_reject_misplaced_options(
    validators: dict[bool, Draft202012Validator],
) -> None:
    data = _input({"preset": "dpa4c-nano-v20261111"})
    for name, value in (
        ("opt_type", "Adam"),
        ("warmup_steps", 1),
        ("systems", "other"),
    ):
        training = {**data["training"], name: value}
        assert not validators[False].is_valid({**data, "training": training})


def test_preset_user_example(validators: dict[bool, Draft202012Validator]) -> None:
    data = _input(
        {
            "preset": "dpa4.5-nano-v20261111",
            "descriptor": {"trainable": True, "seed": 42},
            "fitting_net": {"seed": 42},
            "bridging_method": "ZBL",
            "bridging_clamp": 0.9,
            "_comment": "that's all",
        }
    )
    data["$schema"] = "./deepmd.json"
    del data["learning_rate"]
    assert not validators[False].is_valid(data)
    data["learning_rate"] = {
        "type": "cosine",
        "start_lr": 1.2e-4,
        "stop_lr": 1e-6,
        "warmup_ratio": 0.003,
        "warmup_start_factor": 0.2,
    }
    normalized = resolve_training(copy.deepcopy(data))[0]
    assert normalized["model"]["descriptor"]["type"] == "dpa4"
    _assert_valid(validators[False], data)


def test_compact_preset_with_overrides(
    validators: dict[bool, Draft202012Validator],
) -> None:
    """A compact preset supplies the descriptor and fitting type tags."""
    model = {
        "preset": "DPA4C-NANO-V20261111",
        "descriptor": {"trainable": True},
        "fitting_net": {"seed": 42},
    }
    _assert_valid(validators[False], _input(model))
    model["descriptor"]["trainable"] = "true"
    assert not validators[False].is_valid(_input(model))


@pytest.mark.parametrize(
    "overrides",
    [
        {"preset": "dpa4.5-unknown-v20261111"},
        {"preset": "dpa4.5-nano-v20261111\n"},
        {"preset": 42},
        {"descriptor": {"seed": "forty-two"}},
        {"descriptor": {"use_amp": False}},
        {"descriptor": {"type": "unknown"}},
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
    model = {"preset": "dpa4.5-nano-v20261111", **overrides}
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
            "preset": "dpa4.5-nano-v20261111",
            "type": model_type,
            "descriptor": {"type": "SeZM", "so2_layers": 3},
            "fitting_net": fitting,
        }
    )
    _assert_valid(validators[False], data)
    normalized = resolve_training(data)[0]
    assert normalized["model"]["fitting_net"]["type"] == fitting["type"]


def test_implicit_component_types_use_the_selected_model(
    validators: dict[bool, Draft202012Validator],
) -> None:
    model = {
        "type": "dpa4",
        "type_map": ["O"],
        "descriptor": {"rcut": 5.5},
        "fitting_net": {"seed": 10},
    }
    _assert_valid(validators[False], _input(model))
    model["descriptor"]["use_amp"] = False
    for target in (
        model,
        {"type": "linear_ener", "type_map": ["O"], "weights": "sum", "models": [model]},
        {
            "type_map": ["O"],
            "descriptor": {
                "type": "hybrid",
                "list": [{"type": "se_e2_a", "sel": [4], "use_amp": False}],
            },
            "fitting_net": {},
        },
    ):
        assert not validators[False].is_valid(_input(target))


def test_attention_embedding_mode(validators: dict[bool, Draft202012Validator]) -> None:
    descriptor = {"type": "dpa1", "sel": 4, "tebd_input_mode": "strip"}
    data = _input({"type_map": ["O"], "descriptor": descriptor, "fitting_net": {}})
    _assert_valid(validators[False], data)
    assert (
        resolve_training(data)[0]["model"]["descriptor"]["tebd_input_mode"] == "strip"
    )
    descriptor["stripped_type_embedding"] = False
    assert not validators[False].is_valid(data)
    with pytest.raises(ArgumentKeyError, match="stripped_type_embedding"):
        resolve_training(data)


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


def test_type_names_are_unique_in_each_model(
    validators: dict[bool, Draft202012Validator],
) -> None:
    child = {
        "type_map": ["Fe", "Fe", "Co"],
        "descriptor": {"type": "dpa4c"},
        "fitting_net": {},
    }
    composition = {
        "type": "linear_ener",
        "type_map": ["Co", "Fe"],
        "models": [child],
        "weights": "sum",
        "spin": {"scheme": "NATIVE:ORBIT", "use_spin": [0]},
    }
    for model in (child, composition):
        data = _input(model)
        assert not validators[False].is_valid(data)
        with pytest.raises(ValueError, match="type_map"):
            resolve_training(copy.deepcopy(data))
        with pytest.raises(ValueError, match="type_map"):
            build(model)
    child["type_map"] = ["Fe", "Co"]
    _assert_valid(validators[False], _input(composition))
    resolved = resolve_training(_input(composition))[0]["model"]
    assert resolved["spin"]["scheme"] == "native:soc"
    model = build(resolved)
    assert model.atomic_model.models[0].descriptor.use_spin == [False, True]


def test_linear_children_use_the_parent_interaction_settings(
    validators: dict[bool, Draft202012Validator],
) -> None:
    pair = {"type": "pairtab", "tab_file": "pair.txt", "sel": [1, 1], "rcut": 4.0}
    model = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": [pair],
        "weights": "sum",
    }
    _assert_valid(validators[False], _input(model))
    for child in (
        {"type": "frozen", "model_file": "model.pt"},
        {**pair, "spin": {"use_spin": ["H"]}},
        {**pair, "use_srtab": "other.txt"},
    ):
        assert not validators[False].is_valid(_input({**model, "models": [child]}))


def test_task_name_fields(validators: dict[bool, Draft202012Validator]) -> None:
    preset = {"preset": "dpa4c-nano-v20261111"}
    for multi_task in (False, True):
        entry = preset.copy()
        model = {"model_dict": {"a": entry}} if multi_task else entry
        data = _input(model, multi_task)
        validator = validators[multi_task]
        config = resolve_training(data)[0]["model"]
        if multi_task:
            config = config["model_dict"]["a"]
        misplaced = "task" if multi_task else "model_branch_alias"
        assert misplaced not in config
        entry[misplaced] = "other" if multi_task else ["other"]
        assert not validator.is_valid(data)
        with pytest.raises(ArgumentKeyError, match=misplaced):
            resolve_training(data)
        del entry[misplaced]
        field = "model_branch_alias" if multi_task else "task"
        entry[field] = [" "] if multi_task else ""
        assert not validator.is_valid(data)
        with pytest.raises(ArgumentValueError, match=field):
            resolve_training(data)
        if multi_task:
            entry["model_branch_alias"] = ["random"]
        else:
            entry["task"] = "Random"
        assert not validator.is_valid(data)
        with pytest.raises(ValueError, match="RANDOM"):
            resolve_training(data)

        term = {
            "descriptor": {"type": "se_atten", "sel": 8},
            "fitting_net": {},
            misplaced: None if multi_task else [],
        }
        entry.clear()
        entry.update(type="linear_ener", type_map=["O"], models=[term], weights="sum")
        assert not validator.is_valid(data)
        with pytest.raises(ArgumentKeyError, match=misplaced):
            resolve_training(data)

    for name in ("", " ", "a.b", "RANDOM", "random"):
        data = _input(
            {"preset": "dpa4c-nano-v20261111", "model_dict": {name: {}}}, True
        )
        assert not validators[True].is_valid(data)
        with pytest.raises(ValueError, match=r"model_dict|RANDOM"):
            resolve_training(data)


def test_multi_task_preset_inheritance(
    validators: dict[bool, Draft202012Validator],
) -> None:
    model = {
        "preset": "DPA4.5-Nano-v20261111",
        "descriptor": {"trainable": True},
        "fitting_net": {"seed": 42},
        "model_dict": {
            "a": {},
            "b": {"preset": "dpa4c-mini-v20261111", "descriptor": {"seed": 42}},
        },
    }
    data = _input(model, multi_task=True)
    _assert_valid(validators[True], data)
    resolved, _ = resolve_training(copy.deepcopy(data))
    assert set(resolved["training"]["data_dict"]) == {"a", "b"}
    model["model_dict"]["b"]["descriptor"]["seed"] = "forty-two"
    assert not validators[True].is_valid(_input(model, multi_task=True))


@pytest.mark.parametrize("family", ["dpa4", "SeZM"])
def test_multi_task_inherited_type(
    validators: dict[bool, Draft202012Validator], family: str
) -> None:
    model = {
        "type": family,
        "type_map": ["H"],
        "model_dict": {
            "a": {"descriptor": {"seed": 7}, "fitting_net": {}},
            "b": {
                "type": "standard",
                "descriptor": {"type": "se_e2_a", "sel": [4]},
                "fitting_net": {},
            },
        },
    }
    data = _input(model, multi_task=True)
    _assert_valid(validators[True], data)
    tasks = resolve_training(copy.deepcopy(data))[0]["model"]["model_dict"]
    assert tasks["a"]["descriptor"]["type"] == "dpa4"
    assert tasks["b"]["descriptor"]["type"] == "se_e2_a"
    model["model_dict"]["a"]["descriptor"]["seed"] = "invalid"
    assert not validators[True].is_valid(data)


def test_multi_task_branch_preset_and_shared_references(
    validators: dict[bool, Draft202012Validator],
) -> None:
    model = {
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"type": "dpa4", "trainable": True},
            "spin": {"scheme": "native", "use_spin": ["O"]},
            "bias": {"energy": {"O": -430.1, "H": -13.6}},
        },
        "model_dict": {
            "a": {
                "preset": "dpa4.5-nano-v20261111",
                "type_map": "type_map",
                "descriptor": "descriptor:0",
                "fitting_net": {"seed": 42},
                "spin": "spin",
                "preset_out_bias": "bias",
            }
        },
    }
    _assert_valid(validators[True], _input(model, multi_task=True))
    plain = copy.deepcopy(model)
    branch = plain["model_dict"]["a"]
    del branch["preset"]
    _assert_valid(validators[True], _input(plain, multi_task=True))
    for key, reference in (("type_map", "type_map:1"), ("descriptor", "descriptor:-1")):
        branch[key] = reference
        data = _input(plain, multi_task=True)
        assert not validators[True].is_valid(data)
        with pytest.raises(ValueError, match=key):
            resolve_training(copy.deepcopy(data))
        plain[key] = branch.pop(key)
        assert not validators[True].is_valid(data)
        del plain[key]
        branch[key] = model["model_dict"]["a"][key]
    invalid = _input({**plain, "long_range": 123}, multi_task=True)
    assert not validators[True].is_valid(invalid)
    branch["type"] = "unknown_model"
    assert not validators[True].is_valid(_input(plain, multi_task=True))
    model["preset"] = "dpa4.5-mini-v20261111"
    _assert_valid(validators[True], _input(model, multi_task=True))
    model["model_dict"]["a"]["preset"] = "unknown"
    assert not validators[True].is_valid(_input(model, multi_task=True))


def test_nested_references_are_task_local(
    validators: dict[bool, Draft202012Validator],
) -> None:
    local = {"type": "dpa4c", "seed": 1}
    hybrid = {"type": "hybrid", "list": ["emb:0", local]}
    interaction = {"type": "latent_charge", "charge_net": "charges", "kernel": "les"}
    model = {
        "type_map": ["O", "H"],
        "shared_dict": {
            "emb": {"type": "dpa4c"},
            "charges": {"neuron": [8]},
            "les": {"type": "les"},
        },
        "model_dict": {
            "a": {"descriptor": hybrid, "fitting_net": {}, "long_range": interaction}
        },
    }
    _assert_valid(validators[True], _input(model, multi_task=True))
    model["preset"] = "dpa4c-nano-v20261111"
    _assert_valid(validators[True], _input(model, multi_task=True))
    single = {"preset": model["preset"], "descriptor": hybrid}
    assert not validators[False].is_valid(_input(single))
    single = {"preset": model["preset"], "long_range": interaction}
    assert not validators[False].is_valid(_input(single))
    local["seed"] = "invalid"
    assert not validators[True].is_valid(_input(model, multi_task=True))


@pytest.mark.parametrize(
    "descriptor,scheme", [("dpa4", "native:soc"), ("dpa4c", "native:nonsoc")]
)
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


@pytest.mark.parametrize("multi_task", [False, True])
def test_schema_requires_training_data(
    validators: dict[bool, Draft202012Validator], multi_task: bool
) -> None:
    model: dict[str, Any] = {"preset": "dpa4c-nano-v20261111"}
    if multi_task:
        model = {"model_dict": {"a": model}}
    data = _input(model, multi_task)
    _assert_valid(validators[multi_task], data)
    task = data["training"]["data_dict"]["a"] if multi_task else data["training"]
    del task["training_data"]
    assert not validators[multi_task].is_valid(data)


def test_schema_validates_loss_and_loss_dict_by_key(
    validators: dict[bool, Draft202012Validator],
) -> None:
    single = _input({"preset": "dpa4c-nano-v20261111"})
    _assert_valid(validators[False], single)
    _assert_valid(validators[False], {**single, "loss": {}})
    _assert_valid(validators[False], {**single, "loss": {"start_pref_e": 0.1}})
    _assert_valid(validators[False], {**single, "loss": {"loss_func": "huber"}})
    _assert_valid(
        validators[False],
        {**single, "loss": {"type": "tensor", "pref": 1.0, "pref_atomic": 0.0}},
    )
    for bad_loss in (
        None,
        {"type": "other"},
        {"use_huber": True},
        {"loss_func": "huber", "huber_delta": [1, 2]},
        {"type": "ener_spin", "loss_func": "huber"},
        {"start_pref_e": "high"},
        {"type": "ener", "start_pref_e": "high"},
        {"type": "tensor"},
    ):
        assert not validators[False].is_valid({**single, "loss": bad_loss})

    multi = _input(
        {"preset": "dpa4c-nano-v20261111", "model_dict": {"a": {}, "b": {}}},
        multi_task=True,
    )
    _assert_valid(validators[True], multi)
    _assert_valid(
        validators[True],
        {
            **multi,
            "loss_dict": {
                "a": {"start_pref_e": 0.1},
                "b": {"type": "property", "metric": ["mae"]},
            },
        },
    )
    for bad_loss_dict in (
        None,
        {},
        {"a": 1, "b": {}},
        {"a": {"type": "other"}, "b": {}},
        {"a": {"start_pref_e": "high"}, "b": {}},
        {"a": {"type": "ener", "start_pref_e": "high"}, "b": {}},
        {"a": {"type": "tensor"}, "b": {}},
    ):
        assert not validators[True].is_valid({**multi, "loss_dict": bad_loss_dict})
