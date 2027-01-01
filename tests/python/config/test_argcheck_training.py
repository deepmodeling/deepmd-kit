# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for normalized training arguments."""

import copy
import json
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import pytest
from dargs import (
    Argument,
)
from dargs.dargs import (
    ArgumentError,
    ArgumentKeyError,
    ArgumentTypeError,
)

from deepmd.config.arguments.training import (
    training_args,
)
from deepmd.config.multi_task import (
    SharedGroup,
    SharedReference,
    preprocess_shared_params,
)
from deepmd.config.precision import (
    AmpSchedule,
)
from deepmd.config.training import (
    resolve_full_validation_start_step,
)
from deepmd.dpmodel.descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.options.choices import (
    ComponentFields,
    argument_scope,
)
from deepmd.options import (
    read_json,
)
from deepmd.train.input import (
    bind_tasks,
    normalize,
)
from deepmd.train.workflow import (
    resolve_training,
)

pytestmark = pytest.mark.cpu_ci


def test_amp_schedule() -> None:
    argument = training_args()
    values = argument.normalize_value(
        {"numb_steps": 1, "training_data": {"systems": "dataset"}}
    )
    assert values["enable_amp"] is None
    invalid_ratio = {**values, "enable_amp": "fp16:1.1"}
    with pytest.raises(ValueError, match=r"training\.enable_amp"):
        argument.check_value(invalid_ratio, strict=True)
    with pytest.raises(ValueError, match=r"training\.enable_amp"):
        argument.check({"training": invalid_ratio}, strict=True)
    assert AmpSchedule.parse(None).cutoff_step(17) == 0
    assert AmpSchedule.parse("BF16").cutoff_step(2**54 + 1) == 2**54 + 1
    assert AmpSchedule.parse("Fp16:0.85").cutoff_step(17) == 14
    assert AmpSchedule.parse("bf16:0").cutoff_step(17) == 0
    assert AmpSchedule.parse("bf16:0.57").cutoff_step(10000) == 5700
    assert resolve_full_validation_start_step(0.57, 10000) == 5700
    assert resolve_full_validation_start_step(0.85, 17) == 14
    assert AmpSchedule.parse("fp16").cutoff_step(0) == 0
    for invalid in (
        "",
        "fp32",
        "half",
        "fp16:",
        "bf16:1:1",
        "bf16:inf",
        "fp16:nan",
        "fp16:-0.1",
        "bf16:1.01",
        True,
    ):
        source = _training_input({"systems": "dataset"})
        source["training"]["enable_amp"] = invalid
        with pytest.raises((ValueError, ArgumentError), match="enable_amp"):
            normalize(source)


def test_checkpoint_defaults() -> None:
    argument = training_args()
    values = argument.normalize_value(
        {
            "numb_steps": 1,
            "max_ckpt_keep": 7,
            "training_data": {"systems": "dataset"},
        }
    )
    argument.check_value(values, strict=True)
    assert values["ema_ckpt_keep"] is None
    assert values["reset_data_progress"] is False


def test_reset_data_progress_requires_a_boolean() -> None:
    argument = training_args()
    base = {"numb_steps": 1, "training_data": {"systems": "dataset"}}
    for reset in (True, False):
        values = argument.normalize_value({**base, "reset_data_progress": reset})
        argument.check_value(values, strict=True)
        assert values["reset_data_progress"] is reset

    for invalid in (None, 0, "true"):
        values = argument.normalize_value({**base, "reset_data_progress": invalid})
        with pytest.raises(ArgumentTypeError, match="reset_data_progress"):
            argument.check_value(values, strict=True)


def test_task_sampling_modes() -> None:
    argument = training_args(multi_task=True)
    values = {
        "numb_steps": 1,
        "data_dict": {
            key: {"training_data": {"systems": "dataset"}}
            for key in ("first", "second")
        },
    }
    normalized = argument.normalize_value(values)
    argument.check_value(normalized, strict=True)
    assert "task_sampling" not in normalized
    for mode in ("synchronized", "independent"):
        normalized = argument.normalize_value({**values, "task_sampling": mode})
        argument.check_value(normalized, strict=True)
        assert normalized["task_sampling"] == mode

    for invalid in ("uniform", "", None, 1):
        normalized = argument.normalize_value({**values, "task_sampling": invalid})
        with pytest.raises(ArgumentError, match="task_sampling"):
            argument.check_value(normalized, strict=True)


@pytest.mark.parametrize("mode", ["synchronized", "independent"])
def test_task_sampling_requires_multiple_tasks(mode: str) -> None:
    data = {"systems": "dataset"}
    config = _training_input(data)
    config["training"]["task_sampling"] = mode
    with pytest.raises(ValueError, match="task_sampling requires at least two tasks"):
        normalize(config)

    config["model"] = {"model_dict": {"first": config["model"]}}
    config["training"] = {
        "data_dict": {"first": {"training_data": data}},
        "numb_steps": 1,
        "task_sampling": mode,
    }
    with pytest.raises(ValueError, match="at least two tasks"):
        normalize(config)


def _training_input(data: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": {
            "type_map": ["H"],
            "descriptor": {"type": "se_e2_a", "sel": [1]},
            "fitting_net": {},
        },
        "training": {"numb_steps": 1, "training_data": data},
    }


def test_multitask_descriptor_defaults() -> None:
    """Explicit links determine sharing even when Python reuses a container."""
    tasks = ("first", "second")
    template = {"type_map": ["H"], "descriptor": "radial", "fitting_net": {}}
    config = {
        "model": {
            "shared_dict": {"radial": {"type": "se_e2_r", "sel": [1]}},
            "model_dict": dict.fromkeys(tasks, template),
        },
        "training": {
            "numb_steps": 1,
            "data_dict": {key: {"training_data": {"systems": key}} for key in tasks},
        },
    }
    config["model"], links = preprocess_shared_params(config["model"])
    assert [ref.task for ref in links["radial"].links] == list(tasks)
    models = normalize(config)["model"]["model_dict"]
    models["first"]["descriptor"]["exclude_types"].append([0, 0])
    second = models["second"]["descriptor"]
    assert second["exclude_types"] == []
    assert BaseDescriptor(ntypes=1, **second).get_ntypes() == 1

    # The model type determines the head of each shared Python dictionary.
    first, second = config["model"]["model_dict"].values()
    first.update(type="dpa4", descriptor={"type": "dpa4"})
    second["fitting_net"] = first["fitting_net"]
    for order in (tasks, tasks[::-1]):
        config["model"]["model_dict"] = {
            key: config["model"]["model_dict"][key] for key in order
        }
        models = normalize(config)["model"]["model_dict"]
        assert models["first"]["fitting_net"]["type"] == "dpa4_ener"
        assert models["second"]["fitting_net"]["type"] == "ener"
    assert first["fitting_net"] == {}
    first["model_branch_alias"] = ["second"]
    with pytest.raises(ValueError, match="already belongs"):
        normalize(config)


def test_training_input_and_checkpoint_precision(tmp_path: Path) -> None:
    """An archived execution option is invalid in a training definition."""
    import torch

    from deepmd.checkpoint import (
        read,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

    data = _training_input({"systems": "dataset"})
    data["model"].update(type="dpa4", descriptor={"type": "dpa4", "use_amp": False})
    data["training"].update(enable_tf32=False, enable_amp="bf16")
    data["learning_rate"] = {"start_lr": 1e-3}
    with pytest.raises(ArgumentKeyError, match="use_amp"):
        normalize(data)

    model = copy.deepcopy(data["model"])
    model.update(use_compile=False, enable_tf32=True, data_stat_full=False, lora=None)
    checkpoint = tmp_path / "model.pt"
    torch.save({"_extra_state": {"model_params": model}}, checkpoint)
    state = read(checkpoint).state
    archived = state["_extra_state"]["model_params"]
    for mode in ("init", "finetune"):
        source = TrainingSource(str(checkpoint), mode, archived, state)
        with pytest.raises(ArgumentKeyError, match="use_amp"):
            resolve_training(data, source, use_pretrain_script=True)
    del data["model"]["descriptor"]["use_amp"]
    assert archived == data["model"]
    settings = normalize(data)["training"]
    assert settings["enable_tf32"] is False
    assert settings["enable_amp"] == "bf16"
    model["lora"] = {"rank": 2}
    torch.save({"_extra_state": {"model_params": model}}, checkpoint)
    with pytest.raises(ValueError, match="LoRA"):
        read(checkpoint)


@pytest.mark.parametrize(
    "kind,option,default,override",
    [
        ("HybridMuon", "flash_muon", True, False),
        ("Adam", "adam_eps", 1e-8, 1e-6),
        ("AdamW", "weight_decay", 0.0, 0.01),
    ],
)
def test_optimizer_round_trip(
    kind: str, option: str, default: bool | float, override: bool | float
) -> None:
    """Saved training inputs preserve both defaults and explicit options."""
    source = _training_input({"systems": "dataset"})
    source["optimizer"] = {"type": kind}
    assert normalize(source)["optimizer"][option] == default
    source["optimizer"][option] = override
    normalized = normalize(source)
    assert normalized["optimizer"][option] == override
    assert normalize(normalized) == normalized
    assert normalize({**source, "validating": {}}) == normalized


def test_training_sections_own_their_settings() -> None:
    source = _training_input({"systems": "dataset"})
    source["learning_rate"] = {"start_lr": 1e-3}
    assert resolve_training(source)[0]["optimizer"] == {
        "type": "Adam",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_eps": 1e-8,
        "weight_decay": 0.0,
    }
    source["optimizer"] = {"type": "AdamW", "adam_beta1": 0.8}
    for name, value in (
        ("opt_type", "Adam"),
        ("adam_beta1", 0.95),
        ("warmup_steps", 1),
        ("systems", "other"),
    ):
        training = {**source["training"], name: value}
        with pytest.raises(ArgumentKeyError, match=name):
            resolve_training({**source, "training": training})


def test_training_aliases_and_conflicts(tmp_path: Path) -> None:
    source = _training_input({"systems": "dataset"})
    source["learning_rate"] = {"start_lr": 1e-3}
    source["training"]["num_steps"] = source["training"].pop("numb_steps")
    source["optimizer"] = {"type": "HybridMuon", "muon_momentum": 0.7}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(source))
    result = resolve_training(read_json(path))[0]
    assert result == resolve_training(source)[0]
    assert read_json(path) == source
    for section, field, alias in (
        ("training", "numb_steps", "num_steps"),
        ("optimizer", "momentum", "muon_momentum"),
    ):
        value = source[section][alias]
        assert result[section][field] == value
        assert alias not in result[section]
        source[section][field] = value
        assert resolve_training(source)[0] == result
        source[section][field] = 0
        with pytest.raises(ValueError) as error:
            resolve_training(source)
        assert f"{section}.{field}" in str(error.value)
        assert f"{section}.{alias}" in str(error.value)
        del source[section][field]

    source["optimizer"].update(momentum=0, muon_momentum=0.0)
    assert resolve_training(source)[0]["optimizer"]["momentum"] == 0
    source["optimizer"]["muon_momentum"] = False
    with pytest.raises(ValueError, match=r"optimizer\.muon_momentum"):
        resolve_training(source)


def test_alias_element_types() -> None:
    source = _training_input({"systems": "dataset"})
    source["learning_rate"] = {"start_lr": 1e-3}
    fitting = source["model"]["fitting_net"]
    fitting.update(neuron=[1], n_neuron=[1])
    assert resolve_training(source)[0]["model"]["fitting_net"]["neuron"] == [1]
    for invalid in (True, 1.0):
        fitting["n_neuron"] = [invalid]
        with pytest.raises(ValueError, match=r"model.fitting_net.n_neuron"):
            resolve_training(source)


def test_real_list_aliases() -> None:
    group = {"systems": ["a", "b"], "sys_probs": [0, 1], "sys_weights": [0.0, 1.0]}
    source = _training_input(group)
    source["learning_rate"] = {"start_lr": 1e-3}
    resolved, _ = resolve_training(source)
    assert resolved["training"]["training_data"]["sys_probs"] == [0, 1]
    group["sys_weights"] = [0.0, True]
    with pytest.raises(ValueError, match=r"training.training_data.sys_weights"):
        resolve_training(source)


def test_training_coefficients() -> None:
    source = _training_input({"systems": "dataset"})
    for kind, field, value in (
        ("Adam", "adam_eps", 0.0),
        ("AdamW", "adam_beta2", 1.0),
        ("AdamW", "adam_eps", 0.0),
        ("AdamW", "weight_decay", float("inf")),
    ):
        with pytest.raises(ValueError, match=rf"{kind} optimizer\.{field}"):
            normalize({**source, "optimizer": {"type": kind, field: value}})
    for changes in (
        {"optimizer": {"type": "HybridMuon", "momentum": float("nan")}},
        {"learning_rate": {"start_lr": True}},
        {"learning_rate": {"start_lr": 1e-3, "decay_steps": True}},
        {"validating": {"full_val_start": float("inf")}},
    ):
        with pytest.raises((ValueError, ArgumentError)):
            normalize({**source, **changes})

    for field, value in (
        ("zero_stage", True),
        ("zero_stage", 2),
        ("zero_stage", 3),
        ("ema_decay", False),
        ("ema_ckpt_keep", True),
        ("tensorboard_freq", 1),
    ):
        training = {**source["training"], "tensorboard": True, field: value}
        with pytest.raises((ValueError, ArgumentError), match=field):
            normalize({**source, "training": training})


def test_fitting_widths_and_frame_defaults() -> None:
    source = _training_input({"systems": "dataset"})
    model = source["model"]
    model["descriptor"] = {"type": "dpa4c"}
    for kind, widths in (("ener", []), ("ener", [4]), ("dpa4_ener", [4, 0])):
        model["fitting_net"] = {"type": kind, "neuron": widths}
        assert normalize(source)["model"]["fitting_net"]["neuron"] == widths
    for widths in ([0], [4, 0, 4], [True]):
        model["fitting_net"] = {"neuron": widths}
        with pytest.raises(ArgumentError, match="neuron"):
            normalize(source)

    model["fitting_net"] = {"default_fparam": [1.0]}
    with pytest.raises(ValueError, match="default_fparam"):
        normalize(source)
    model["fitting_net"].update(numb_fparam=1, default_fparam=[1e7], precision="double")
    model["long_range"] = {"type": "latent_charge", "charge_net": {"neuron": [0]}}
    with pytest.raises(ArgumentError, match="neuron"):
        normalize(source)
    model["long_range"]["charge_net"] = {"neuron": [], "precision": "half"}
    with pytest.raises(ValueError, match="default_fparam"):
        normalize(source)
    model["fitting_net"]["default_fparam"] = [True]
    with pytest.raises(ValueError, match="default_fparam"):
        normalize(source)
    model["fitting_net"]["default_fparam"] = [0.5]
    normalize(source)


def test_tensor_and_population_fitting_options() -> None:
    source = _training_input({"systems": "dataset"})
    for options in (
        {"type": "polar", "trainable": False},
        {"type": "dipole", "trainable": [False, True], "neuron": [8]},
        {"type": "population", "numb_fparam": 1, "default_fparam": [0.75]},
    ):
        source["model"]["fitting_net"] = options
        normalized = normalize(source)
        fitting = normalized["model"]["fitting_net"]
        assert all(fitting[key] == value for key, value in options.items())
        assert normalize(normalized) == normalized


def test_charge_embedding_defaults() -> None:
    source = _training_input({"systems": "dataset"})
    descriptor = {"type": "dpa4c", "add_chg_spin_ebd": True}
    source["model"]["descriptor"] = descriptor
    for pair in (None, [-100.0, 0], [99, 99.0]):
        descriptor["default_chg_spin"] = pair
        assert normalize(source)["model"]["descriptor"]["default_chg_spin"] == pair
    for pair in ([0], [0.5, 1], [100, 1], [0, 100]):
        descriptor["default_chg_spin"] = pair
        with pytest.raises(ValueError, match=r"charge|multiplicity"):
            normalize(source)


def test_shared_reference_constraints() -> None:
    config = {
        "shared_dict": {"types": ["H"], "backbone": {"type": "dpa4c"}},
        "type_map": "types",
        "descriptor": "backbone",
    }
    expanded, groups = preprocess_shared_params({**config, "model_dict": {"task": {}}})
    assert not groups
    assert expanded["model_dict"]["task"]["descriptor"] == {"type": "dpa4c"}
    for branch in (
        {"type_map": "types:0"},
        {"descriptor": "backbone:-1"},
        {"descriptor": "backbone:1"},
        None,
    ):
        with pytest.raises(ValueError, match="task"):
            preprocess_shared_params({**config, "model_dict": {"task": branch}})


def test_shared_reference_checkpoint_roundtrip() -> None:
    """Hybrid positions and partial sharing survive the serialized field name."""
    link = {
        "model_key": "task",
        "shared_type": "descriptor_hybrid_1",
        "shared_level": "1",
    }
    owner = {"model_key": "owner", "shared_type": "descriptor", "shared_level": 0}
    group = SharedGroup.from_checkpoint({"links": [link, owner]})
    assert group.links == (
        SharedReference("task", "descriptor", 1, 1),
        SharedReference("owner", "descriptor"),
    )
    assert group.to_checkpoint("DescrptDPA1") == {
        "type": "DescrptDPA1",
        "links": [{**link, "shared_level": 1}, owner],
    }
    for invalid in (True, -1):
        with pytest.raises(ValueError, match="sharing level"):
            SharedGroup.from_checkpoint({"links": [{**link, "shared_level": invalid}]})


def test_data_layout_preserves_decay_schedule() -> None:
    from deepmd.train.update.learning_rate import (
        LearningRateExp,
    )

    for interval in ({}, {"decay_steps": 100}, {"decay_steps": 25}):
        rates = {"start_lr": 1e-3, "decay_rate": 0.9, **interval}
        for budget in ("stop_batch", "numb_steps"):
            source = _training_input({"systems": "dataset"})
            source["learning_rate"] = rates
            del source["training"]["numb_steps"]
            source["training"][budget] = 100
            config, _ = resolve_training(source)
            options = config["learning_rate"]
            assert options.pop("type") == "exp"
            schedule = LearningRateExp(num_steps=100, **options)
            expected = [
                1e-3 * 0.9 ** (step // interval.get("decay_steps", 5000))
                for step in range(100)
            ]
            assert [schedule.value(step) for step in range(100)] == pytest.approx(
                expected
            )


def test_training_groups_normalize_aliases_without_mutating_input() -> None:
    source = _training_input(
        [
            {
                "systems": "first.lmdb",
                "prob": 0.6,
                "auto_prob_style": "prob_sys_size;0:1:1",
            },
            {
                "systems": ["second.lmdb", "third.lmdb"],
                "prob": 0.4,
                "sys_weights": [0.25, 0.75],
                "_comment": "within-group weights",
            },
        ]
    )
    original = copy.deepcopy(source)

    groups = normalize(source)["training"]["training_data"]

    assert source == original
    assert groups[0]["auto_prob"] == "prob_sys_size;0:1:1"
    assert "auto_prob_style" not in groups[0]
    assert groups[1]["auto_prob"] == "prob_sys_size"
    assert groups[1]["sys_probs"] == [0.25, 0.75]
    assert "_comment" not in groups[1]
    assert groups[0]["batch_size"] == groups[1]["batch_size"] == "auto"
    assert [group["prob"] for group in groups] == [0.6, 0.4]


@pytest.mark.parametrize(
    "groups,error,reason",
    [
        ([], ValueError, "nonempty list"),
        (
            [{"systems": "dataset", "unknown_option": True}],
            ArgumentKeyError,
            "unknown_option",
        ),
        ([{"systems": "dataset", "prob": -0.1}], ValueError, "non-negative"),
        ([{"systems": "dataset", "prob": 0.6}], ValueError, "remaining probability"),
        ([{"systems": "dataset", "prob": float("nan")}], ValueError, "finite"),
        ([{"systems": "dataset", "auto_prob": "unknown"}], ValueError, "auto_prob"),
        (
            [{"systems": "dataset", "auto_prob": "prob_sys_size;12"}],
            ValueError,
            "start:end:weight",
        ),
        (
            [{"systems": "dataset", "auto_prob": "prob_sys_size;0:1:nan"}],
            ValueError,
            "finite",
        ),
        ([{"systems": "dataset", "sys_probs": [True]}], ValueError, "real numbers"),
        (
            [{"systems": "dataset", "sys_probs": [0.4, 0.2]}],
            ValueError,
            "remaining probability",
        ),
    ],
)
def test_invalid_training_groups_are_rejected(
    groups: list[dict[str, Any]], error: type[Exception], reason: str
) -> None:
    with pytest.raises(error, match=reason):
        normalize(_training_input(groups))


def test_named_data_group_error_path() -> None:
    tasks = ("first", "second")
    source = _training_input({"systems": "a"})
    source["model"] = {"model_dict": dict.fromkeys(tasks, source["model"])}
    data = {"systems": "a"}
    source["training"] = {
        "numb_steps": 1,
        "data_dict": {name: {"training_data": [data, data]} for name in tasks},
    }
    groups = source["training"]["data_dict"]["second"]["training_data"]
    for field in ("systems", "prob", "min_pair_dist"):
        groups[1] = {} if field == "systems" else {**data, field: "bad"}
        with pytest.raises(
            ArgumentError, match=f"training/data_dict/second/training_data/1.*{field}"
        ):
            normalize(source)


def test_nested_plugin_defaults() -> None:
    """One definition serves all nested uses without sharing mutable defaults."""
    plugins = ComponentFields("descriptor")
    revision = 0

    @plugins.register("leaf", alias=["legacy"])
    def fields() -> list[Argument]:
        nonlocal revision
        revision += 1
        return [Argument("items", list, optional=True, default=[revision])]

    @plugins.register("parent", alias=["root"], doc="Nested field")
    def parent() -> Argument:
        leaf = plugins.get_argument("leaf")
        leaf.doc = "Nested items"
        return Argument("parent", dict, [leaf])

    leaf, nested = plugins.choices()
    assert leaf.alias == ("legacy",)
    assert nested.alias == ("root",) and nested.doc == "Nested field"
    with pytest.raises(ValueError, match="legacy"):
        plugins.register("legacy")(parent)
    direct = leaf.normalize_value({})
    child = nested.normalize_value({"leaf": {}})["leaf"]
    assert direct == child == {"items": [1]}
    direct["items"].append(0)
    assert child["items"] == [1]
    assert plugins.get_argument("leaf").normalize_value({}) == {"items": [2]}
    with argument_scope():
        nested = plugins.get_argument("parent")
        nested.sub_fields["leaf"].sub_fields["items"].default.append(4)
        direct_leaf = plugins.get_argument("leaf")
        assert not direct_leaf.doc
        assert direct_leaf.normalize_value({}) == {"items": [3]}


@pytest.mark.parametrize(
    "task_names", [None, ("only",), ("Default",), ("first", "second")]
)
def test_omitted_loss_resolves_independent_energy_defaults(
    task_names: tuple[str, ...] | None,
) -> None:
    """Omitting loss or loss_dict resolves the default ener objective per task."""
    data = {"training_data": {"systems": ["dataset"]}}
    model: dict[str, Any] = {"preset": "dpa4c-nano-v20261111"}
    training: dict[str, Any] = {"numb_steps": 10}
    if task_names is None:
        training.update(data)
    else:
        model["model_dict"] = {name: {} for name in task_names}
        training["data_dict"] = {name: copy.deepcopy(data) for name in task_names}
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": training,
    }
    explicit = copy.deepcopy(config)
    if task_names is None:
        explicit["loss"] = {}
    else:
        explicit["loss_dict"] = {name: {} for name in task_names}

    resolved, _ = resolve_training(copy.deepcopy(config))
    expected, _ = resolve_training(explicit)
    assert resolved == expected

    tasks = list(bind_tasks(resolved))
    assert [task.key for task in tasks] == list(task_names or ("Default",))
    for task in tasks:
        assert task.loss_params["type"] == "ener"
        assert task.loss_params["start_pref_e"] == 0.02
        assert task.loss_params["limit_pref_e"] == 1.0
    if len(tasks) > 1:
        assert tasks[0].loss_params is not tasks[1].loss_params
        resolved["loss_dict"][tasks[0].key]["start_pref_e"] = 5.0
        assert resolved["loss_dict"][tasks[1].key]["start_pref_e"] == 0.02


def test_omitted_single_task_loss_supports_full_validation() -> None:
    """Full validation sees the default energy weights when loss is omitted."""
    config = _training_input({"systems": "train"})
    config["learning_rate"] = {"start_lr": 0.001}
    config["training"]["validation_data"] = {"systems": "valid"}
    config["validating"] = {"full_validation": True}

    normalized, _ = resolve_training(copy.deepcopy(config))
    assert normalized["loss"]["type"] == "ener"
    assert normalized["loss"]["start_pref_e"] == 0.02
    assert normalized["loss"]["limit_pref_e"] == 1.0

    config["validating"]["validation_metric"] = "V:MAE"
    with pytest.raises(ValueError, match="start_pref_v"):
        resolve_training(config)


@pytest.mark.parametrize("task_names", [("only",), ("first", "second")])
def test_explicit_loss_dict_must_still_cover_every_task(
    task_names: tuple[str, ...],
) -> None:
    """An explicit loss_dict cannot omit tasks or supply unknown task names."""
    model = {
        "model_dict": {
            name: {
                "type_map": ["H"],
                "descriptor": {"type": "se_e2_a", "sel": [1]},
                "fitting_net": {},
            }
            for name in task_names
        }
    }
    base = {
        "model": model,
        "training": {
            "numb_steps": 1,
            "data_dict": {
                name: {"training_data": {"systems": "dataset"}} for name in task_names
            },
        },
    }
    for bad_loss_dict, message in (
        ({}, task_names[0]),
        ({"other": {}, **{name: {} for name in task_names[1:]}}, task_names[0]),
        ({**{name: {} for name in task_names}, "extra": {}}, "unknown tasks"),
    ):
        cfg = {**copy.deepcopy(base), "loss_dict": bad_loss_dict}
        with pytest.raises(ValueError, match=message):
            normalize(cfg)


@pytest.mark.parametrize(
    "task_names,expected_location",
    [
        (None, "training"),
        (("only",), "training/data_dict/only"),
        (("first", "second"), "training/data_dict/second"),
    ],
)
def test_missing_training_data_is_diagnosed_upfront(
    task_names: tuple[str, ...] | None,
    expected_location: str,
) -> None:
    """Complete inputs reject omitted training_data before task readers open."""
    model: dict[str, Any] = {
        "type_map": ["H"],
        "descriptor": {"type": "se_e2_a", "sel": [1]},
        "fitting_net": {},
    }
    training: dict[str, Any] = {"numb_steps": 1}
    if task_names is not None:
        model = {"model_dict": {name: copy.deepcopy(model) for name in task_names}}
        training["data_dict"] = {
            name: {"training_data": {"systems": "dataset"}} for name in task_names
        }
        del training["data_dict"][task_names[-1]]["training_data"]
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": training,
    }

    with pytest.raises(ArgumentKeyError, match=expected_location):
        resolve_training(copy.deepcopy(config))
