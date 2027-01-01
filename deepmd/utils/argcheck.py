# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input definitions, plugin registration and normalization."""

import json
from copy import (
    copy,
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
from deepmd.config.arguments.common import (
    ACTIVATION_FN_DICT,
    BACKEND_DOCUMENTATION,
    PRECISION_DICT,
    BackendDocumentation,
    list_to_doc,
    make_link,
    supported_backends,
)
from deepmd.config.arguments.data import (
    normalize_training_groups,
    training_data_args,
    validation_data_args,
)
from deepmd.config.arguments.descriptor import (
    descrpt_args_plugin,
    descrpt_dpa2_args,
    descrpt_dpa3_args,
    descrpt_dpa4c_args,
    descrpt_hybrid_args,
    descrpt_local_frame_args,
    descrpt_se_a_args,
    descrpt_se_a_ebd_v2_args,
    descrpt_se_a_mask_args,
    descrpt_se_a_tpe_args,
    descrpt_se_atten_args,
    descrpt_se_atten_v2_args,
    descrpt_se_e3_tebd_args,
    descrpt_se_r_args,
    descrpt_se_t_args,
    descrpt_se_zm_args,
    descrpt_unimol_args,
    descrpt_variant_type_args,
)
from deepmd.config.arguments.experts import (
    validate_moe_configuration,
)
from deepmd.config.arguments.fitting import (
    fitting_args_plugin,
    fitting_dipole,
    fitting_dos,
    fitting_ener,
    fitting_polar,
    fitting_property,
    fitting_sezm_ener,
    fitting_variant_type_args,
)
from deepmd.config.arguments.long_range import (
    interaction_kernel_args_plugin,
    long_range_args,
    long_range_args_plugin,
)
from deepmd.config.arguments.loss import (
    loss_args,
    loss_args_plugin,
    loss_dos,
    loss_ener,
    loss_ener_spin,
    loss_property,
    loss_tensor,
)
from deepmd.config.arguments.model import (
    hybrid_model_args_plugin,
    model_args,
    model_args_plugin,
    modifier_args_plugin,
    sezm_model_args,
    standard_model_args,
    type_embedding_args,
)
from deepmd.config.arguments.model_checks import (
    check_model_config,
    resolve_property_heads,
    validate_no_multitask_lora,
)
from deepmd.config.arguments.nvnmd import (
    nvnmd_args,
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
    get_full_validation_metric_prefactors,
    is_valid_full_validation_metric,
    validate_full_validation_config,
    validating_args,
)
from deepmd.evaluation.metrics import (
    normalize_full_validation_metric,
    resolve_full_validation_start_step,
)

__all__ = [
    "ACTIVATION_FN_DICT",
    "BACKEND_DOCUMENTATION",
    "PRECISION_DICT",
    "ArgsPlugin",
    "BackendDocumentation",
    "descrpt_args_plugin",
    "descrpt_dpa2_args",
    "descrpt_dpa3_args",
    "descrpt_dpa4c_args",
    "descrpt_hybrid_args",
    "descrpt_local_frame_args",
    "descrpt_se_a_args",
    "descrpt_se_a_ebd_v2_args",
    "descrpt_se_a_mask_args",
    "descrpt_se_a_tpe_args",
    "descrpt_se_atten_args",
    "descrpt_se_atten_v2_args",
    "descrpt_se_e3_tebd_args",
    "descrpt_se_r_args",
    "descrpt_se_t_args",
    "descrpt_se_zm_args",
    "descrpt_unimol_args",
    "descrpt_variant_type_args",
    "fitting_args_plugin",
    "fitting_dipole",
    "fitting_dos",
    "fitting_ener",
    "fitting_polar",
    "fitting_property",
    "fitting_sezm_ener",
    "fitting_variant_type_args",
    "gen_args",
    "gen_args_multi_task",
    "gen_doc",
    "gen_json",
    "gen_json_schema",
    "get_full_validation_metric_prefactors",
    "hybrid_model_args_plugin",
    "interaction_kernel_args_plugin",
    "is_valid_full_validation_metric",
    "learning_rate_args",
    "list_to_doc",
    "long_range_args",
    "long_range_args_plugin",
    "loss_args",
    "loss_args_plugin",
    "loss_dos",
    "loss_ener",
    "loss_ener_spin",
    "loss_property",
    "loss_tensor",
    "lr_args_plugin",
    "make_link",
    "model_args",
    "model_args_plugin",
    "modifier_args_plugin",
    "normalize",
    "normalize_full_validation_metric",
    "opt_args_plugin",
    "optimizer_args",
    "resolve_full_validation_start_step",
    "sezm_model_args",
    "standard_model_args",
    "supported_backends",
    "training_args",
    "training_data_args",
    "type_embedding_args",
    "validate_full_validation_config",
    "validate_moe_configuration",
    "validate_no_multitask_lora",
    "validating_args",
    "validation_data_args",
]


def _multi_model_args(model: Argument) -> Argument:
    model_dict = copy(model)
    model_dict.name = "model_dict"
    model_dict.repeat = True
    model_dict.fold_subdoc = True
    model_dict.doc = (
        "The multiple definition of the model, used in the multi-task mode."
    )
    doc_shared_dict = "The definition of the shared parameters used in the `model_dict` within multi-task mode."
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
    loss_dict.doc = "The multiple definition of the loss, used in the multi-task mode."
    return loss_dict


def _sections(model: Argument, multi_task: bool) -> list[Argument]:
    return [
        _multi_model_args(model) if multi_task else model,
        learning_rate_args(fold_subdoc=multi_task),
        optimizer_args(fold_subdoc=multi_task),
        _multi_loss_args() if multi_task else loss_args(),
        training_args(multi_task=multi_task),
        validating_args(),
        nvnmd_args(fold_subdoc=multi_task),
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


def gen_json(multi_task: bool = False, **kwargs: Any) -> str:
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
    from deepmd.config.schema import (
        with_data_groups,
        with_model_presets,
    )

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


def normalize(
    data: dict[str, Any],
    multi_task: bool = False,
    *,
    check: bool = True,
    backend: str | None = None,
) -> dict[str, Any]:
    """Normalize config values and optionally run strict schema checks."""
    if backend == "pt_expt":
        from deepmd.pt_expt import (
            _load_plugins,
        )

        _load_plugins()
    training = data.get("training", {})
    optimizer = data.get("optimizer")
    if backend is None:
        _check_enable_amp(training.get("enable_amp"))
    else:
        from deepmd.dpmodel.train.entrypoint import (
            validate_training_backend,
        )

        validate_training_backend(training, backend, optimizer=optimizer)
    if "model_prob_policy" in training and (
        not multi_task or len(data.get("model", {}).get("model_dict", {})) < 2
    ):
        raise ValueError("training.model_prob_policy requires at least two tasks")
    if backend in (None, "pt_expt") and isinstance(data.get("model"), dict):
        data = {**data, "model": resolve_property_heads(data["model"], multi_task)}
    base = Argument("base", dict, gen_args(multi_task=multi_task))
    data = base.normalize_value(data, trim_pattern="_*")
    if backend is not None:
        from deepmd.config.loss import (
            validate_loss_backend,
        )

        # A reusable input must not turn another backend's schema defaults
        # into explicit optimizer requests on the next read.
        if optimizer is not None:
            if backend == "jax" and "flash_muon" not in optimizer:
                data["optimizer"].pop("flash_muon", None)
            elif backend == "tf2" and "adam_eps" not in optimizer:
                data["optimizer"].pop("adam_eps", None)

        losses = (
            data.get("loss_dict", {}).values()
            if multi_task
            else (data.get("loss", {}),)
        )
        for loss in losses:
            validate_loss_backend(loss, backend)
    normalize_training_groups(
        data.get("training", {}),
        base.sub_fields["training"],
        multi_task=multi_task,
        check=check,
    )
    if check:
        base.check_value(data, strict=True)
    validate_full_validation_config(data, multi_task=multi_task)
    check_model_config(data, multi_task=multi_task, backend=backend)
    return data
