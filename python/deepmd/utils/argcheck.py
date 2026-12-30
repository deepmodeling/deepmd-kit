# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input definitions, plugin registration and normalization."""

import json
from copy import (
    copy,
    deepcopy,
)
from typing import (
    Any,
)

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
    normalize_training_groups,
)
from deepmd.config.arguments.descriptor import (
    descrpt_args_plugin,
    descrpt_dpa4c_args,
    descrpt_se_a_args,
)
from deepmd.config.arguments.fitting import (
    fitting_args_plugin,
)
from deepmd.config.arguments.long_range import (
    interaction_kernel_args_plugin,
    long_range_args_plugin,
)
from deepmd.config.arguments.loss import (
    loss_args,
    loss_args_plugin,
)
from deepmd.config.arguments.model import (
    hybrid_model_args_plugin,
    model_args,
    model_args_plugin,
)
from deepmd.config.arguments.model_checks import (
    check_model_config,
)
from deepmd.config.arguments.optimization import (
    learning_rate_args,
    lr_args_plugin,
    opt_args_plugin,
    optimizer_args,
)
from deepmd.config.arguments.plugin import (
    ArgsPlugin,
    argument_scope,
)
from deepmd.config.arguments.training import (
    _check_enable_amp,
    training_args,
)
from deepmd.config.arguments.validation import (
    validate_full_validation_config,
    validating_args,
)
from deepmd.config.compat import (
    drop_retired_defaults,
)
from deepmd.config.schema import (
    with_data_groups,
    with_model_presets,
)

__all__ = [
    "ArgsPlugin",
    "descrpt_args_plugin",
    "descrpt_dpa4c_args",
    "descrpt_se_a_args",
    "fitting_args_plugin",
    "gen_args",
    "gen_args_multi_task",
    "gen_doc",
    "gen_json",
    "gen_json_schema",
    "hybrid_model_args_plugin",
    "interaction_kernel_args_plugin",
    "learning_rate_args",
    "long_range_args_plugin",
    "loss_args",
    "loss_args_plugin",
    "lr_args_plugin",
    "model_args",
    "model_args_plugin",
    "normalize",
    "opt_args_plugin",
    "optimizer_args",
    "training_args",
    "validate_full_validation_config",
    "validating_args",
]


def _multi_model_args(model: Argument) -> Argument:
    model_dict = copy(model)
    model_dict.name = "model_dict"
    model_dict.repeat = True
    model_dict.fold_subdoc = True
    model_dict.doc = "Model definitions keyed by task name."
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


def _multi_loss_args() -> Argument:
    loss_dict = loss_args()
    loss_dict.name = "loss_dict"
    loss_dict.repeat = True
    loss_dict.fold_subdoc = True
    loss_dict.doc = "Loss definitions keyed by task name."
    return loss_dict


def _sections(model: Argument, multi_task: bool) -> list[Argument]:
    return [
        _multi_model_args(model) if multi_task else model,
        learning_rate_args(fold_subdoc=multi_task),
        optimizer_args(fold_subdoc=multi_task),
        _multi_loss_args() if multi_task else loss_args(),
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


def gen_doc(
    *,
    make_anchor: bool = True,
    make_link: bool = True,
    multi_task: bool = False,
    **kwargs: Any,
) -> str:
    """Render the input argument documentation as reStructuredText."""
    return "\n\n".join(
        section.gen_doc(
            make_anchor=make_anchor or make_link, make_link=make_link, **kwargs
        )
        for section in gen_args(multi_task=multi_task)
    )


def gen_json(multi_task: bool = False) -> str:
    """Serialize the training input definitions."""
    return json.dumps(gen_args(multi_task=multi_task), cls=ArgumentEncoder)


@argument_scope()
def gen_json_schema(multi_task: bool = False) -> str:
    """Generate JSON schema.

    Returns
    -------
    str
        JSON schema.
    """
    model = model_args()
    arg = Argument(
        "DeePMD-kit",
        dict,
        _sections(model, multi_task),
        doc=f"DeePMD-kit {__version__}",
    )
    schema = with_data_groups(generate_json_schema(arg), multi_task)
    model_schema = (
        generate_json_schema(model) if multi_task else schema["properties"]["model"]
    )
    return json.dumps(with_model_presets(schema, model_schema, multi_task))


def _copy_default(argument: Argument, record: dict[str, Any], path: list[str]) -> None:
    """Give repeated tasks and hybrid components independent mutable defaults."""
    value = record.get(argument.name)
    if value is argument.default and isinstance(value, (list, dict)):
        record[argument.name] = deepcopy(value)


@argument_scope()
def normalize(
    data: dict[str, Any],
    multi_task: bool = False,
    *,
    check: bool = True,
) -> dict[str, Any]:
    """Normalize config values and optionally run strict schema checks."""
    training = data.get("training", {})
    _check_enable_amp(training.get("enable_amp"))
    if "model_prob_policy" in training and (
        not multi_task or len(data.get("model", {}).get("model_dict", {})) < 2
    ):
        raise ValueError("training.model_prob_policy requires at least two tasks")
    base = Argument("base", dict, gen_args(multi_task=multi_task))
    data = base.normalize_value(data, trim_pattern="_*")
    # Repeated sections reuse one Argument. dargs inserts its mutable
    # defaults by reference, even across otherwise independent branches.
    base.traverse_value(data, key_hook=_copy_default)
    drop_retired_defaults(data)
    normalize_training_groups(
        data.get("training", {}),
        base.sub_fields["training"],
        multi_task=multi_task,
        check=check,
    )
    if check:
        base.check_value(data, strict=True)
    validate_full_validation_config(data, multi_task=multi_task)
    check_model_config(data)
    return data
