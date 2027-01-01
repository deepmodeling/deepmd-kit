# SPDX-License-Identifier: LGPL-3.0-or-later
"""Effective model definitions shared by restoration and parameter transfer."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from functools import (
    cache,
)
from inspect import (
    signature,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.components import (
    DPA4_DESCRIPTOR_TYPES,
    DPA4_TYPES,
    canonical_descriptor_type,
)
from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
)
from deepmd.config.multi_task import (
    split_shared_reference,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.dpa2 import (
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.type_tables import (
    TypeSelection,
)
from deepmd.dpmodel.options.composition import (
    TASK_OPTIONS,
    descriptor_leaves,
    has_bridging,
    validate_linear_sharing,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

MODEL_VERSION = 4


@cache
def _embedding_defaults(kind: str) -> dict[str, Any]:
    """Read the SE and DPA1 constructor defaults shared by model versions 3 and 4."""
    component = BaseDescriptor.get_class_by_type(kind)
    parameters = signature(component.__init__).parameters
    # The training schema supplies different defaults for these physical fields.
    fields = (
        "neuron",
        "axis_neuron",
        "type_one_side",
        "smooth_type_embedding",
        "set_davg_zero",
        "use_tebd_bias",
        "precision",
    )
    return {name: parameters[name].default for name in fields if name in parameters}


def _hybrid_child(child: dict[str, Any]) -> dict[str, Any]:
    """Resolve settings omitted by programmatic descriptor construction."""
    kind = canonical_descriptor_type(child["type"])
    if kind in ("se_e2_a", "se_e2_r", "se_e3", "se_e3_tebd", "se_atten", "se_atten_v2"):
        defaults = _embedding_defaults(kind)
        return {**deepcopy(defaults), **child}
    if kind == "dpa2":
        repinit = RepinitArgs.deserialize(child["repinit"], name="repinit")
        return {**child, "repinit": repinit.serialize()}
    if kind == "dpa3":
        repflow = RepFlowArgs.deserialize(child["repflow"], name="repflow")
        return {**child, "repflow": repflow.serialize()}
    return child


def _descriptor_settings(descriptor: dict[str, Any], family: str | None = None) -> None:
    """Keep the model definition independent of the training precision policy."""
    for leaf in descriptor_leaves(descriptor):
        if leaf.get("type", family) in DPA4_DESCRIPTOR_TYPES:
            leaf.pop("use_amp", None)


def _decode_model_options(
    model: dict[str, Any], shared: dict[str, Any] | None = None
) -> None:
    """Keep the effective model definition from an archived training record."""
    if model.get("type") == "frozen":
        raise ValueError(
            "Unsupported checkpoint with type='frozen'. "
            "Use a self-contained .pt model without external model references."
        )
    if model.pop("lora", None) is not None:
        raise ValueError("The checkpoint contains unsupported LoRA parameters.")
    model.pop("data_bias_nsample", None)
    if "model_dict" in model:
        shared = model.get("shared_dict", {})
        # A saved preset can contain both the resolved tasks and the original
        # declarations used when rebuilding shared components.
        for entry in shared.values():
            if isinstance(entry, dict):
                _descriptor_settings(entry)
        for branch in model["model_dict"].values():
            _decode_model_options(branch, shared)
        return

    descriptor = model.get("descriptor")
    if isinstance(descriptor, str) and shared:
        descriptor = shared.get(split_shared_reference(descriptor)[0])
    if isinstance(descriptor, dict):
        _descriptor_settings(descriptor, model.get("type"))

    for key in ("data_stat_full", "srtab_add_bias"):
        if isinstance(model.get(key), bool):
            del model[key]
    if model.get("type") in DPA4_TYPES:
        for key in ("use_compile", "enable_tf32"):
            if isinstance(model.get(key), bool):
                del model[key]

    if model.get("type") == "linear_ener":
        validate_linear_sharing(model)
        model.pop("shared_dict", None)
        for child in model.get("models", []):
            # A stored task owns its sampling and source settings. A learned
            # term can also carry inactive defaults from a standalone model.
            for key in TASK_OPTIONS:
                child.pop(key, None)
            if not has_bridging(child):
                for key in BRIDGING_OPTIONS:
                    child.pop(key, None)
            _decode_model_options(child, shared)


def decode_definitions(model: dict[str, Any], version: int) -> None:
    """Resolve archived defaults once, before projecting or transferring tasks."""
    if version not in (3, MODEL_VERSION):
        raise ValueError(f"Unsupported checkpoint model version {version!r}.")
    _decode_model_options(model)
    branches = model.get("model_dict", {DEFAULT_TASK_KEY: model})
    for task, branch in branches.items():
        for index, term in enumerate(branch.get("models", [branch])):
            descriptor = term.get("descriptor")
            if not isinstance(descriptor, dict) or descriptor.get("type") != "hybrid":
                continue
            if version == 3:
                # pt_expt selected slots from the parent before applying each
                # child's switch, even outside the child's radial cutoff.
                descriptor["_slot_cutoff"] = "parent"
                descriptor["list"] = [
                    _hybrid_child(child) for child in descriptor["list"]
                ]
            elif "_slot_cutoff" not in descriptor:
                path = f"models[{index}]." if "models" in branch else ""
                raise ValueError(
                    f"Task {task!r} lacks {path}descriptor._slot_cutoff "
                    f"for the version {version} hybrid descriptor."
                )


def record_definition(model: torch.nn.Module, params: dict[str, Any]) -> dict[str, Any]:
    """Record component settings that cannot be inferred from the weights."""

    def term(config: dict[str, Any], index: int | None = None) -> dict[str, Any]:
        descriptor = config.get("descriptor")
        if not isinstance(descriptor, dict) or descriptor.get("type") != "hybrid":
            return config
        hybrid = (
            model.get_descriptor()
            if index is None
            else model.atomic_model.models[index].descriptor
        )
        return {
            **config,
            "descriptor": {
                **descriptor,
                "_slot_cutoff": hybrid.slot_cutoff,
                "list": [_hybrid_child(child) for child in descriptor["list"]],
            },
        }

    if "models" in params:
        children = [term(child, i) for i, child in enumerate(params["models"])]
        return {**params, "models": children}
    params = term(params)
    head = params.get("fitting_net")
    if isinstance(head, dict) and getattr(model, "output_kind", None) == "property":
        head = {
            **head,
            "distinguish_types": model.get_fitting_net().get_distinguish_types(),
        }
        return {**params, "fitting_net": head}
    return params


def checkpoint_descriptor(
    config: dict,
    state: dict[str, Any],
    key: str,
    type_maps: tuple[list[str], list[str]] | None = None,
    *,
    source: dict[str, Any] | None = None,
) -> dict:
    """Bind the saved neighborhood and pair features to a compatible descriptor.

    Each ordered pair includes the prior columns of both elements. For a
    fine-tuning target, select rows in target order and keep the padding row.
    """
    if config.get("type") == "hybrid":
        children = [
            checkpoint_descriptor(
                child, state, f"{key}descrpt_list.{index}.", type_maps
            )
            for index, child in enumerate(config["list"])
        ]
        if (
            source is not None
            and "_slot_cutoff" in source
            and DescrptHybrid.slot_layout(config) == DescrptHybrid.slot_layout(source)
        ):
            config = {**config, "slot_cutoff": source["_slot_cutoff"]}
        return {**config, "list": children}
    prior = state.get(key + "pair_film.periodic_prior")
    if prior is None:
        return config
    table = to_numpy_array(prior)
    rows = table.copy() if type_maps is None else TypeSelection(*type_maps).rows(table)
    return {**config, "periodic_prior": rows}


def restore_definition(data: dict, state: dict[str, Any], prefix: str) -> dict:
    """Restore recorded component settings and arrays before constructing a task.

    The expanded composition and hybrid descriptor lists have the same
    order as their registered modules. A switching potential places the
    learned descriptor first and its spline grid second.
    """
    atomic = f"{prefix}atomic_model."
    task = prefix.removeprefix("model.").removesuffix(".")
    params = state.get("_extra_state", {}).get("model_params", {})
    saved = params.get("model_dict", {task: params}).get(task, {})

    def table(index: int) -> tuple[np.ndarray, np.ndarray]:
        key = f"{atomic}models.{index}."
        info = state.get(key + "tab_info")
        values = state.get(key + "tab_data")
        if info is None or values is None:
            raise ValueError(
                f"Missing pair table at {key!r}. Expected tab_info and tab_data."
            )
        return to_numpy_array(info), to_numpy_array(values)

    def term(config: dict, index: int | None = None) -> dict:
        if "descriptor" not in config:
            return config
        key = atomic if index is None else f"{atomic}models.{index}."
        # The DPA4 energy network stores its output projection separately
        # from its hidden layers. An implicit fitting must match that layout.
        fitting = config.get("fitting_net", {})
        if fitting.get("type") == "unimol_pretrain" or (
            fitting.get("type") == "polar" and not fitting.get("shift_diag", True)
        ):
            # These heads ignored assigned offsets in checkpoint inputs.
            config = {**config, "preset_out_bias": None}
        if (
            "type" not in fitting
            and config["descriptor"].get("type") in DPA4_TYPES
            and key + "fitting_net.nets._module_networks.0.output_layer.w" in state
        ):
            config = {**config, "fitting_net": {**fitting, "type": "dpa4_ener"}}
        source = saved
        if index is not None and "models" in saved:
            source = saved["models"][index]
        return {
            **config,
            "descriptor": checkpoint_descriptor(
                config["descriptor"],
                state,
                key + "descriptor.",
                source=source.get("descriptor"),
            ),
        }

    if "use_srtab" in data:
        # In pt_expt records without an effective reference, switching
        # omitted the preset on the learned term even when requested.
        references = state.get("_extra_state", {}).get("srtab_vacuum_ref", {})
        learned = term(data, 0)
        fitting = {
            **learned.get("fitting_net", {}),
            "vacuum_ref": references.get(task, False),
        }
        return {**learned, "use_srtab": table(1), "fitting_net": fitting}
    if "models" not in data:
        return term(data)
    children = [
        {**child, "tab_file": table(index)}
        if child.get("type") == "pairtab"
        else term(child, index)
        for index, child in enumerate(data["models"])
    ]
    return {**data, "models": children}
