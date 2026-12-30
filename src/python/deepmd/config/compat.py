# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conversion of stored training inputs to the current schema."""

import warnings
from typing import (
    Any,
)

import numpy as np

from deepmd.components import (
    DPA4_DESCRIPTOR_TYPES,
    DPA4_TYPES,
)
from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
)
from deepmd.config.model import (
    TASK_OPTIONS,
    descriptor_leaves,
    has_bridging,
    validate_linear_sharing,
)
from deepmd.config.multi_task import (
    split_shared_reference,
)
from deepmd.config.output_bias import (
    resolve_preset_out_bias_tables,
)
from deepmd.config.presets import (
    expand_model_preset,
)

_SET_PREFIX_MESSAGE = "Removed set_prefix. Training reads data from set.* directories."


def data_sections(config: dict[str, Any]) -> dict[str, Any]:
    """Locate tasks and datasets without loading model assets or optimizer options.

    Flat inputs and scripts with ``training.systems`` predate the dedicated
    ``training_data`` section. Only data selection applies to flat scripts.
    """
    training = config.get("training", config)
    if "systems" not in training:
        return config
    if "training_data" in training:
        raise ValueError("Both systems and training_data are present.")
    fields = (
        "systems",
        "batch_size",
        "sys_prob",
        "sys_probs",
        "sys_weights",
        "auto_prob",
        "auto_prob_style",
    )
    inputs = {key: value for key, value in training.items() if key in fields}
    if "sys_prob" in inputs and "sys_probs" not in inputs:
        inputs["sys_probs"] = inputs.pop("sys_prob")
    if "training" not in config:
        return {
            "model": {"type_map": config.get("type_map")},
            "training": {"training_data": inputs},
        }
    options = {
        key: value
        for key, value in training.items()
        if key not in fields and key != "set_prefix"
    }
    return {**config, "training": {**options, "training_data": inputs}}


def remove_decay_rate(jdata: dict[str, Any]) -> None:
    """Replace decay_rate with the implied final learning rate."""
    lr = jdata.get("learning_rate", {})
    if "decay_rate" in lr:
        decay_rate = lr["decay_rate"]
        start_lr = lr["start_lr"]
        stop_step = jdata["training"]["stop_batch"]
        decay_steps = lr["decay_steps"]
        stop_lr = np.exp(np.log(decay_rate) * (stop_step / decay_steps)) * start_lr
        lr["stop_lr"] = stop_lr
        lr.pop("decay_rate")


def migrate_training_warmup(
    jdata: dict[str, Any], warning: bool = True
) -> dict[str, Any]:
    """Move training warmup settings, rejecting duplicate definitions first."""
    training = jdata.get("training")
    if not isinstance(training, dict):
        return jdata

    warmup_keys = ("warmup_steps", "warmup_ratio", "warmup_start_factor")
    legacy_keys = [key for key in warmup_keys if key in training]
    if not legacy_keys:
        return jdata

    lr = jdata.get("learning_rate")
    if not isinstance(lr, dict):
        for key in legacy_keys:
            training.pop(key)
        if warning:
            warnings.warn(
                "Found legacy warmup settings under training, but learning_rate "
                "is missing or invalid. The warmup keys were removed from training."
            )
        return jdata

    conflict_keys = [key for key in legacy_keys if key in lr]
    if conflict_keys:
        raise ValueError(
            "Conflicting warmup settings found in both 'training' and "
            f"'learning_rate': {', '.join(conflict_keys)}. "
            "Please define warmup settings only in 'learning_rate'."
        )

    for key in legacy_keys:
        lr[key] = training.pop(key)
    if warning:
        warnings.warn(
            "Moved legacy warmup settings from training to learning_rate: "
            f"{', '.join(legacy_keys)}.",
            stacklevel=2,
        )
    return jdata


def update_deepmd_input(jdata: dict[str, Any], warning: bool = True) -> dict[str, Any]:
    """Expand model presets and translate a training script to the current schema."""
    if "model" in jdata:
        jdata["model"] = expand_model_preset(jdata["model"])
    return migrate_training_input(jdata, warning=warning)


def migrate_training_input(
    jdata: dict[str, Any],
    warning: bool = True,
    *,
    recorded: dict[str, Any] | None = None,
    bias_files: set[str] | None = None,
) -> dict[str, Any]:
    """Translate historical inputs after model sharing and inheritance are resolved."""
    if "model" not in jdata:
        raise ValueError(
            "Training requires a model section. Set model.type_map in dataset element order "
            "or choose a model preset."
        )
    training = jdata.get("training", {})
    if "systems" in training:
        if warning and "set_prefix" in training:
            warnings.warn(_SET_PREFIX_MESSAGE, stacklevel=2)
        jdata = data_sections(jdata)
        training = jdata["training"]
        remove_decay_rate(jdata)
    if "numb_test" in training:
        training.pop("numb_test")
        if warning:
            warnings.warn(
                "Removed training.numb_test. Set training.validation_data.batch_size "
                "to choose the number of frames per validation batch.",
                stacklevel=2,
            )
    migrate_training_warmup(jdata, warning=warning)
    _migrate_optimizer(jdata, warning=warning)
    model = resolve_preset_out_bias_tables(
        jdata["model"], recorded=recorded, files=bias_files
    )
    jdata["model"] = drop_retired_window_options(model)
    drop_retired_defaults(jdata, warning=warning, recorded=recorded)
    return jdata


def _migrate_optimizer(jdata: dict[str, Any], *, warning: bool) -> None:
    """Training-level values take precedence over the optimizer section."""
    training_cfg = jdata.get("training", {})
    optimizer_cfg = jdata.get("optimizer", {})
    if not isinstance(optimizer_cfg, dict):
        raise ValueError(f"optimizer must be a mapping, got {optimizer_cfg!r}.")

    keys = (
        "opt_type",
        "weight_decay",
        "momentum",
        "muon_momentum",
        "adam_beta1",
        "adam_beta2",
        "lr_adjust",
        "lr_adjust_coeff",
    )
    legacy = {key: training_cfg.pop(key) for key in keys if key in training_cfg}
    if not legacy:
        return
    if "opt_type" in legacy:
        legacy["type"] = legacy.pop("opt_type")
    jdata["optimizer"] = {**optimizer_cfg, **legacy}
    if warning:
        message = (
            "Moved optimizer settings from training to optimizer. "
            "Training values take precedence."
        )
        conflicts = [
            f"training.{'opt_type' if key == 'type' else key} overrides optimizer.{key}"
            for key in legacy
            if key in optimizer_cfg
        ]
        if conflicts:
            message += " " + ", ".join(conflicts) + "."
        warnings.warn(message, DeprecationWarning, stacklevel=2)


_RETIRED_WINDOW_KEYS = (
    "bridging_r_inner",
    "bridging_r_outer",
    "bridging_fraction_inner",
    "bridging_fraction_outer",
)


def drop_retired_window_options(model: Any) -> Any:
    """Remove obsolete window settings unless an active bridge needs validation.

    Children of a composition containing an inner potential retain their
    original settings. The input is never modified.
    """
    if not isinstance(model, dict):
        return model
    if not has_bridging(model):
        model = {
            key: value
            for key, value in model.items()
            if key not in _RETIRED_WINDOW_KEYS
        }
    if isinstance(model.get("model_dict"), dict):
        model = {
            **model,
            "model_dict": {
                key: drop_retired_window_options(branch)
                for key, branch in model["model_dict"].items()
            },
        }
    children = model.get("models")
    if isinstance(children, list) and not any(
        isinstance(child, dict) and child.get("type") == "inner_potential"
        for child in children
    ):
        model = {
            **model,
            "models": [drop_retired_window_options(child) for child in children],
        }
    return model


def _descriptor_settings(descriptor: dict[str, Any], family: str | None = None) -> None:
    """Keep the model definition independent of the training precision policy."""
    for leaf in descriptor_leaves(descriptor):
        if leaf.get("type", family) in DPA4_DESCRIPTOR_TYPES:
            leaf.pop("use_amp", None)


def _drop_model_options(
    model: dict[str, Any],
    *,
    checkpoint: bool,
    shared: dict[str, Any] | None = None,
    recorded: dict[str, Any] | None = None,
) -> None:
    """Keep effective settings for each model and its shared components."""
    model.pop("data_bias_nsample", None)
    if "model_dict" in model:
        shared = model.get("shared_dict", {})
        if checkpoint:
            # Resolved task records can coexist with the original declarations
            # used to rebuild shared components when a preset is restored.
            for entry in shared.values():
                if isinstance(entry, dict):
                    _descriptor_settings(entry)
        saved = recorded.get("model_dict", {}) if recorded else {}
        for name, branch in model["model_dict"].items():
            _drop_model_options(
                branch, checkpoint=checkpoint, shared=shared, recorded=saved.get(name)
            )
        return

    if checkpoint:
        descriptor = model.get("descriptor")
        if isinstance(descriptor, str) and shared:
            descriptor = shared.get(split_shared_reference(descriptor)[0])
        if isinstance(descriptor, dict):
            _descriptor_settings(descriptor, model.get("type"))
    defaults: dict[str, bool | None] = {"data_stat_full": False, "srtab_add_bias": True}
    if model.get("type") in DPA4_TYPES:
        defaults.update(use_compile=False, enable_tf32=True, lora=None)
    for key, default in defaults.items():
        value = model.get(key)
        if value is default or (checkpoint and isinstance(value, type(default))):
            model.pop(key, None)

    if model.get("type") == "linear_ener":
        validate_linear_sharing(model)
        model.pop("shared_dict", None)
        for child in model.get("models", []):
            if checkpoint or recorded is not None:
                # The task record determines the sampling and head settings
                # in a checkpoint, independently of any values on its terms.
                for key in TASK_OPTIONS:
                    if key in child and recorded is not None and key in recorded:
                        model.setdefault(key, recorded[key])
                    child.pop(key, None)
            # Normalized standalone inputs can leave inactive bridge settings
            # on a saved child. Active bridges still require an explicit term.
            if not has_bridging(child):
                for key in BRIDGING_OPTIONS:
                    child.pop(key, None)
            _drop_model_options(child, checkpoint=checkpoint, shared=shared)


def _drop_set_prefix(section: Any, warning: bool) -> None:
    if isinstance(section, dict) and "set_prefix" in section:
        del section["set_prefix"]
        if warning:
            warnings.warn(_SET_PREFIX_MESSAGE, FutureWarning, stacklevel=3)


def drop_retired_defaults(
    data: dict[str, Any],
    *,
    warning: bool = True,
    recorded: dict[str, Any] | None = None,
) -> None:
    """Accept inert fields in stored inputs, keeping active overrides for validation."""
    training = data.get("training", {})
    if type(training.get("acc_freq")) is int and training["acc_freq"] == 1:
        del training["acc_freq"]
    for task in training.get("data_dict", {"": training}).values():
        groups = task.get("training_data")
        for group in groups if isinstance(groups, list) else (groups,):
            _drop_set_prefix(group, warning)
        _drop_set_prefix(task.get("validation_data"), warning)
    rate = data.get("learning_rate")
    if isinstance(rate, dict):
        rate.pop("scale_by_worker", None)
    _drop_model_options(data.get("model", {}), checkpoint=False, recorded=recorded)


def drop_inert_checkpoint_options(model: dict[str, Any]) -> None:
    """Separate a saved model definition from its training and execution settings."""
    _drop_model_options(model, checkpoint=True)
