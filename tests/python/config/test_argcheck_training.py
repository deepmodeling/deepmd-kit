# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for normalized training arguments."""

import copy
from typing import (
    Any,
)

import pytest
from dargs.dargs import (
    ArgumentError,
    ArgumentKeyError,
    ArgumentTypeError,
)

from deepmd.config.arguments.training import (
    training_args,
)
from deepmd.config.compat import (
    drop_inert_checkpoint_options,
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.config.precision import (
    AmpSchedule,
)
from deepmd.dpmodel.descriptor import (
    BaseDescriptor,
)


def test_amp_schedule() -> None:
    argument = training_args()
    values = argument.normalize_value({"numb_steps": 1})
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
        with pytest.raises(ValueError, match=r"training\.enable_amp"):
            normalize({"training": {"enable_amp": invalid}})


def test_checkpoint_defaults() -> None:
    argument = training_args()
    values = argument.normalize_value({"numb_steps": 1, "max_ckpt_keep": 7})
    argument.check_value(values, strict=True)
    assert values["ema_ckpt_keep"] is None
    assert values["reset_data_progress"] is False


def test_reset_data_progress_requires_a_boolean() -> None:
    argument = training_args()
    for reset in (True, False):
        values = argument.normalize_value(
            {"numb_steps": 1, "reset_data_progress": reset}
        )
        argument.check_value(values, strict=True)
        assert values["reset_data_progress"] is reset

    for invalid in (None, 0, "true"):
        values = argument.normalize_value(
            {"numb_steps": 1, "reset_data_progress": invalid}
        )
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


def test_task_sampling_requires_multiple_tasks() -> None:
    values = {"numb_steps": 1, "task_sampling": "independent"}
    single = training_args()
    with pytest.raises(ArgumentError, match="task_sampling"):
        single.check_value(single.normalize_value(values), strict=True)

    multi = training_args(multi_task=True)
    one_task = {"first": {"training_data": {"systems": "dataset"}}}
    normalized = multi.normalize_value({**values, "data_dict": one_task})
    with pytest.raises(ValueError, match="at least two tasks"):
        multi.check({"training": normalized}, strict=True)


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
    """Each task can adjust exclusions without changing another radial model."""
    tasks = ("first", "second")
    config = {
        "model": {
            "model_dict": {
                key: {
                    "type_map": ["H"],
                    "descriptor": {"type": "se_e2_r", "sel": [1]},
                    "fitting_net": {},
                }
                for key in tasks
            }
        },
        "training": {
            "numb_steps": 1,
            "data_dict": {key: {"training_data": {"systems": key}} for key in tasks},
        },
    }
    models = normalize(config, multi_task=True)["model"]["model_dict"]
    models["first"]["descriptor"]["exclude_types"].append([0, 0])
    second = models["second"]["descriptor"]
    assert second["exclude_types"] == []
    assert BaseDescriptor(ntypes=1, **second).get_ntypes() == 1


def test_stored_dpa4_input_preserves_training_controls() -> None:
    """Discard inert defaults from saved inputs without changing training precision."""
    defaults = {
        "data_stat_full": False,
        "srtab_add_bias": True,
        "use_compile": False,
        "enable_tf32": True,
        "lora": None,
    }
    source = _training_input({"systems": "dataset"})
    source["model"].update(type="dpa4", descriptor={"type": "dpa4"}, **defaults)
    source["training"].update(acc_freq=1, enable_tf32=False)

    normalized = normalize(source)
    assert defaults.keys().isdisjoint(normalized["model"])
    assert "acc_freq" not in normalized["training"]
    assert normalized["training"]["enable_tf32"] is False

    source["model"]["enable_tf32"] = False
    source["training"]["enable_tf32"] = True
    with pytest.raises(ArgumentKeyError, match="enable_tf32"):
        normalize(source)

    drop_inert_checkpoint_options(source["model"])
    inherited = normalize(source)
    assert inherited["model"] == normalized["model"]
    assert inherited["training"]["enable_tf32"] is True

    source["training"]["acc_freq"] = 2
    with pytest.raises(ArgumentKeyError, match="acc_freq"):
        normalize(source)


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
    assert normalize(normalized)["optimizer"] == normalized["optimizer"]


def test_optimizer_defaults_and_training_overrides() -> None:
    """Explicit optimizer settings survive input migration and normalization."""
    source = _training_input({"systems": "dataset"})
    defaults = normalize(source)["optimizer"]
    assert defaults == {
        "type": "Adam",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_eps": 1e-8,
        "weight_decay": 0.0,
    }
    source["optimizer"] = {"adam_beta1": 0.8, "adam_eps": 1e-6}
    source["training"].update(opt_type="AdamW", adam_beta1=0.95)
    migrated = update_deepmd_input(source, warning=False)
    assert {"opt_type", "adam_beta1"}.isdisjoint(migrated["training"])
    assert normalize(migrated)["optimizer"] == {
        **defaults,
        "type": "AdamW",
        "adam_beta1": 0.95,
        "adam_eps": 1e-6,
    }


def test_training_groups_normalize_aliases_without_mutating_input() -> None:
    source = _training_input(
        [
            {
                "systems": "first.lmdb",
                "prob": 0.6,
                "auto_prob_style": "prob_sys_size;0:1:1",
            },
            {"systems": ["second.lmdb", "third.lmdb"], "prob": 0.4},
        ]
    )
    original = copy.deepcopy(source)

    groups = normalize(source)["training"]["training_data"]

    assert source == original
    assert groups[0]["auto_prob"] == "prob_sys_size;0:1:1"
    assert "auto_prob_style" not in groups[0]
    assert groups[1]["auto_prob"] == "prob_sys_size"
    assert groups[0]["batch_size"] == groups[1]["batch_size"] == "auto"
    assert [group["prob"] for group in groups] == [0.6, 0.4]


def test_legacy_training_dictionary_remains_a_dictionary() -> None:
    group = normalize(_training_input({"systems": "dataset"}))["training"][
        "training_data"
    ]

    assert isinstance(group, dict)
    assert group["auto_prob"] == "prob_sys_size"
    assert group["batch_size"] == "auto"


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [{"systems": "dataset", "unknown_option": True}],
        [{"systems": "dataset", "prob": -0.1}],
        [{"systems": "dataset", "prob": 0.6}],
        [{"systems": "dataset", "prob": float("nan")}],
    ],
)
def test_invalid_training_groups_are_rejected(groups: list[dict[str, Any]]) -> None:
    with pytest.raises((ArgumentError, ValueError)):
        normalize(_training_input(groups))
