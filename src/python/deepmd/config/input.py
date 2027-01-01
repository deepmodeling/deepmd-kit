# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input parsing, normalization and reference documentation."""

import json
from collections.abc import (
    Mapping,
)
from copy import (
    copy,
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import yaml
from dargs import (
    Argument,
    ArgumentEncoder,
)
from dargs.json_schema import (
    generate_json_schema,
)

from deepmd import (
    __version__,
)
from deepmd.config.arguments.data import (
    validate_training_groups,
)
from deepmd.config.arguments.loss import (
    loss_args,
)
from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.config.arguments.model_checks import (
    check_model_config,
)
from deepmd.config.arguments.optimization import (
    learning_rate_args,
    optimizer_args,
)
from deepmd.config.arguments.plugin import (
    argument_scope,
)
from deepmd.config.arguments.training import (
    training_args,
)
from deepmd.config.arguments.validation import (
    validate_full_validation_config,
    validating_args,
)
from deepmd.config.branches import (
    task_aliases,
)
from deepmd.config.compat import (
    drop_retired_defaults,
)
from deepmd.config.learning_rate import (
    training_stop_lr,
)
from deepmd.config.model import (
    resolve_spin_protection,
    resolve_task_options,
)
from deepmd.config.multi_task import (
    validate_tasks,
)
from deepmd.config.precision import (
    AmpSchedule,
)
from deepmd.config.presets import (
    MODEL_PRESETS,
)
from deepmd.config.schema import (
    with_loss_schema,
    with_model_presets,
    with_training_schema,
)
from deepmd.config.training import (
    check_task_names,
    validate_task_choices,
)


def j_loader(filename: str | Path) -> dict[str, Any]:
    """Read a JSON or YAML input without expanding presets or defaults."""
    path = Path(filename)
    if path.suffix.endswith("json"):
        load = json.load
    elif path.suffix.endswith(("yml", "yaml")):
        load = yaml.safe_load
    else:
        raise TypeError(
            f"Unsupported input file {str(path)!r}. Use a .json, .yaml or .yml file."
        )
    with path.open() as stream:
        return load(stream)


def _multi_model_args(model: Argument) -> Argument:
    model_dict = copy(model)
    model_dict.name = "model_dict"
    model_dict.repeat = True
    model_dict.fold_subdoc = True
    model_dict.doc = (
        "Model definitions keyed by task name. Use nonempty names without dots. "
        "The name ``RANDOM`` is reserved in every capitalization."
    )
    doc_shared_dict = (
        "Named components and settings referenced by the tasks in `model_dict`."
    )
    return Argument(
        "model",
        dict,
        [
            model_dict,
            Argument(
                "shared_dict", dict, optional=True, default={}, doc=doc_shared_dict
            ),
        ],
    )


def _sections(model: Argument, multi_task: bool) -> list[Argument]:
    return [
        _multi_model_args(model) if multi_task else model,
        learning_rate_args(fold_subdoc=multi_task),
        optimizer_args(fold_subdoc=multi_task),
        loss_args(multi_task=multi_task),
        training_args(multi_task=multi_task),
        validating_args(),
    ]


@argument_scope()
def gen_args(multi_task: bool = False) -> list[Argument]:
    """Build the ordered training input sections."""
    return _sections(model_args(), multi_task)


def gen_args_multi_task() -> Argument:
    """Generate multi-task arguments."""
    return Argument(
        "multi-task",
        dict,
        sub_fields=gen_args(multi_task=True),
        doc="Multi-task arguments.",
    )


def gen_preset_doc() -> str:
    """Describe model presets and overrides for online and offline references."""
    names = ", ".join(f"``{name}``" for name in MODEL_PRESETS)
    return (
        "Set ``model.preset`` to select an architecture by case-insensitive name. "
        "A preset supplies model settings only. Explicit lists, including "
        "``type_map``, replace entire lists. Override individual ``descriptor`` and "
        "``fitting_net`` fields by keeping the component type or using an alias "
        "of that type. Changing the type replaces the entire component. "
        "When a preset sets a per-block schedule such as ``l_schedule``, "
        "that schedule takes precedence over ``n_blocks`` and ``lmax``; "
        "override the schedule (and matching per-block lists) or set it to "
        "``null`` to change depth or degree. "
        "A preset beside ``model_dict`` supplies defaults for all tasks and for "
        "descriptors and fitting networks referenced in ``shared_dict``. "
        "Individual tasks can select their own presets. On restart, "
        "a task using a preset takes its defaults from the checkpoint, "
        "then applies explicit overrides from the input. "
        "Check ``out.json`` for the resolved settings. "
        f"Installed presets are {names}."
    )


def gen_doc(
    *,
    make_anchor: bool = True,
    make_link: bool = True,
    multi_task: bool = False,
    **kwargs: Any,
) -> str:
    """Render the input argument documentation as reStructuredText."""
    sections = (
        section.gen_doc(
            make_anchor=make_anchor or make_link, make_link=make_link, **kwargs
        )
        for section in gen_args(multi_task=multi_task)
    )
    return "\n\n".join((gen_preset_doc(), *sections))


def gen_json(multi_task: bool = False) -> str:
    """Serialize the training input definitions."""
    return json.dumps(gen_args(multi_task=multi_task), cls=ArgumentEncoder)


@argument_scope()
def gen_json_schema(multi_task: bool = False) -> str:
    """Generate a JSON Schema that accepts unexpanded presets and data groups."""
    model = model_args()
    arg = Argument(
        "DeePMD-kit",
        dict,
        _sections(model, multi_task),
        doc=f"DeePMD-kit {__version__}",
    )
    schema = with_loss_schema(
        with_training_schema(generate_json_schema(arg), multi_task),
        multi_task,
    )
    model_schema = (
        generate_json_schema(model) if multi_task else schema["properties"]["model"]
    )
    return json.dumps(with_model_presets(schema, model_schema, multi_task))


def _copy_default(argument: Argument, record: dict[str, Any], path: list[str]) -> None:
    """Give repeated tasks and hybrid components independent mutable defaults."""
    value = record.get(argument.name)
    if value is argument.default and isinstance(value, (list, dict)):
        record[argument.name] = deepcopy(value)


def _copy_input(value: Any) -> Any:
    """Copy each occurrence of a YAML alias before adding context-specific defaults."""
    if isinstance(value, dict):
        return {key: _copy_input(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_input(item) for item in value]
    return value


@argument_scope()
def normalize(
    data: dict[str, Any],
    multi_task: bool = False,
    *,
    check: bool = True,
    pretrained: bool = False,
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize training options, preserving pretrained expert slots on transfer."""
    raw_training = data.get("training")
    if isinstance(raw_training, Mapping):
        AmpSchedule.parse(raw_training.get("enable_amp"))
    base = Argument("base", dict, gen_args(multi_task=multi_task))
    # Model and data checks can run without a training schedule. The training
    # entry point requires the starting rate before opening any datasets.
    base.sub_fields["learning_rate"].optional = True
    data = _copy_input(data)
    model = data.get("model")
    if isinstance(model, dict) and multi_task:
        validate_tasks(model.get("model_dict"))
    drop_retired_defaults(data)
    if isinstance(model, dict):
        branches = model["model_dict"] if multi_task else {"": model}
        saved = (recorded or {}).get("model_dict", {"": recorded})
        for key, task in branches.items():
            resolve_task_options(task)
            resolve_spin_protection(task, saved.get(key))
    data = base.normalize_value(data, inplace=True, trim_pattern="_*")
    model = data.get("model")
    tasks = model.get("model_dict", {}) if isinstance(model, Mapping) else {}
    if multi_task:
        if "loss_dict" not in data and isinstance(tasks, Mapping):
            data["loss_dict"] = base.sub_fields["loss_dict"].normalize_value(
                {key: {} for key in tasks}
            )
    elif "loss" not in data:
        data["loss"] = base.sub_fields["loss"].normalize_value({})
    # Repeated sections reuse one Argument. dargs inserts its mutable
    # defaults by reference, even across otherwise independent branches.
    base.traverse_value(data, key_hook=_copy_default)
    learning_rate = data.get("learning_rate")
    if isinstance(learning_rate, dict):
        learning_rate["stop_lr"] = training_stop_lr(learning_rate)

    training = data.get("training", {})
    if multi_task and check and isinstance(tasks, Mapping):
        check_task_names(
            tasks,
            "training.data_dict",
            training.get("data_dict", {}) if isinstance(training, Mapping) else None,
        )
        if "loss_dict" in data:
            check_task_names(tasks, "loss_dict", data["loss_dict"])
    if not check:
        validate_task_choices(
            training if isinstance(training, Mapping) else {},
            len(tasks) if multi_task and isinstance(tasks, Mapping) else 1,
        )
    if check:
        base.check_value(data, strict=True)
        if multi_task:
            task_aliases(tasks)
    validate_training_groups(training, multi_task=multi_task)
    validate_full_validation_config(data, multi_task=multi_task)
    check_model_config(data, pretrained=pretrained)
    return data
