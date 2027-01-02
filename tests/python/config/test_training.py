# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import json
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import pytest
from dargs.dargs import (
    ArgumentError,
    ArgumentKeyError,
    ArgumentTypeError,
)

from deepmd.config.input import (
    read_json,
)
from deepmd.train.options.precision import (
    AmpSchedule,
)
from deepmd.train.options.training import (
    training_args,
)
from deepmd.train.options.validation import (
    resolve_full_validation_start_step,
)
from deepmd.train.session.input import (
    normalize,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.training.config import (
    single_species_input,
)


@pytest.mark.cpu_ci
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
        source = single_species_input({"systems": "dataset"})
        source["training"]["enable_amp"] = invalid
        with pytest.raises((ValueError, ArgumentError), match="enable_amp"):
            normalize(source)


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
@pytest.mark.parametrize("mode", ["synchronized", "independent"])
def test_task_sampling_requires_multiple_tasks(mode: str) -> None:
    data = {"systems": "dataset"}
    config = single_species_input(data)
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


@pytest.mark.cpu_ci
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
    source = single_species_input({"systems": "dataset"})
    source["optimizer"] = {"type": kind}
    assert normalize(source)["optimizer"][option] == default
    source["optimizer"][option] = override
    normalized = normalize(source)
    assert normalized["optimizer"][option] == override
    assert normalize(normalized) == normalized
    assert normalize({**source, "validating": {}}) == normalized


@pytest.mark.cpu_ci
def test_training_sections_own_their_settings() -> None:
    source = single_species_input({"systems": "dataset"})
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


@pytest.mark.cpu_ci
def test_training_aliases_and_conflicts(tmp_path: Path) -> None:
    source = single_species_input({"systems": "dataset"})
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


@pytest.mark.cpu_ci
def test_alias_element_types() -> None:
    source = single_species_input({"systems": "dataset"})
    source["learning_rate"] = {"start_lr": 1e-3}
    fitting = source["model"]["fitting_net"]
    fitting.update(neuron=[1], n_neuron=[1])
    assert resolve_training(source)[0]["model"]["fitting_net"]["neuron"] == [1]
    for invalid in (True, 1.0):
        fitting["n_neuron"] = [invalid]
        with pytest.raises(ValueError, match=r"model.fitting_net.n_neuron"):
            resolve_training(source)


@pytest.mark.cpu_ci
def test_real_list_aliases() -> None:
    group = {"systems": ["a", "b"], "sys_probs": [0, 1], "sys_weights": [0.0, 1.0]}
    source = single_species_input(group)
    source["learning_rate"] = {"start_lr": 1e-3}
    resolved, _ = resolve_training(source)
    assert resolved["training"]["training_data"]["sys_probs"] == [0, 1]
    group["sys_weights"] = [0.0, True]
    with pytest.raises(ValueError, match=r"training.training_data.sys_weights"):
        resolve_training(source)


@pytest.mark.cpu_ci
def test_training_coefficients() -> None:
    source = single_species_input({"systems": "dataset"})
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


@pytest.mark.cpu_ci
def test_data_layout_preserves_decay_schedule() -> None:
    from deepmd.train.schedule.learning_rate import (
        LearningRateExp,
    )

    for interval in ({}, {"decay_steps": 100}, {"decay_steps": 25}):
        rates = {"start_lr": 1e-3, "decay_rate": 0.9, **interval}
        for budget in ("stop_batch", "numb_steps"):
            source = single_species_input({"systems": "dataset"})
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


@pytest.mark.cpu_ci
def test_training_groups_normalize_aliases_without_mutating_input() -> None:
    source = single_species_input(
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


@pytest.mark.cpu_ci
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
        normalize(single_species_input(groups))


@pytest.mark.cpu_ci
def test_named_data_group_error_path() -> None:
    tasks = ("first", "second")
    source = single_species_input({"systems": "a"})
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
