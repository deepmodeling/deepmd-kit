# SPDX-License-Identifier: LGPL-3.0-or-later
"""Effective model definitions shared by restoration and parameter transfer."""

from __future__ import (
    annotations,
)

import logging
from collections.abc import (
    Mapping,
    MutableMapping,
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
from deepmd.dpmodel.definition import (
    MODEL_VERSION,
    TaskDefinition,
    component_records,
    descriptor_options,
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
    resolve_spin_protection,
    validate_linear_sharing,
)
from deepmd.dpmodel.options.fitting import (
    fitting_output_kind,
)
from deepmd.dpmodel.spin import (
    normalize_spin_scheme,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)


def _descriptor_settings(
    descriptor: dict[str, Any], version: int, family: str | None = None
) -> None:
    """Recover the physical settings of archived descriptors."""
    for leaf in descriptor_leaves(descriptor):
        kind = canonical_descriptor_type(leaf.get("type", family or ""))
        if kind in DPA4_DESCRIPTOR_TYPES:
            leaf.pop("use_amp", None)
        if version != 3 or kind not in ("se_atten", "se_atten_v2"):
            continue
        # In pt_expt a non-null boolean overrides even the fixed strip
        # mode of se_atten_v2. Its smooth switch remains active in concat.
        stripped = leaf.pop("stripped_type_embedding", None)
        if kind == "se_atten_v2" and stripped is False:
            kind = "se_atten"
            leaf["smooth_type_embedding"] = True
        leaf["type"] = kind
        if kind == "se_atten" and stripped is not None:
            leaf["tebd_input_mode"] = "strip" if stripped else "concat"
    for leaf in descriptor_leaves(descriptor):
        leaf.update(descriptor_options(leaf))


def _decode_model_options(
    model: dict[str, Any], version: int, shared: dict[str, Any] | None = None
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
                _descriptor_settings(entry, version)
        for branch in model["model_dict"].values():
            branch.pop("task", None)
            _decode_model_options(branch, version, shared)
        return

    normalize_spin_scheme(model)
    descriptor = model.get("descriptor")
    if isinstance(descriptor, str) and shared:
        descriptor = shared.get(split_shared_reference(descriptor)[0])
    if isinstance(descriptor, dict):
        _descriptor_settings(descriptor, version, model.get("type"))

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
            _decode_model_options(child, version, shared)


def decode_definitions(model: dict[str, Any], version: int) -> None:
    """Resolve archived defaults once, before projecting or transferring tasks."""
    if type(version) is not int or version not in (3, MODEL_VERSION):
        raise ValueError(f"Unsupported checkpoint model version {version!r}.")
    if "preset" in model or any(
        "preset" in branch for branch in model.get("model_dict", {}).values()
    ):
        if version != 3:
            raise ValueError("A v4 checkpoint requires an expanded model definition.")
        from deepmd.checkpoint.v3 import (
            resolve_presets,
        )

        resolve_presets(model)
    # Branch aliases apply only to members of a named collection.
    model.pop("model_branch_alias", None)
    _decode_model_options(model, version)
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
            elif "_slot_cutoff" not in descriptor:
                path = f"models[{index}]." if "models" in branch else ""
                raise ValueError(
                    f"Task {task!r} lacks {path}descriptor._slot_cutoff "
                    f"for the version {version} hybrid descriptor."
                )


def resolve_precisions(model: dict[str, Any], state: Mapping[str, Any]) -> None:
    """Bind interface-dependent declarations to their stored projection weights.

    Physical buffers can have independent accumulation precision. The dense
    matrices belong to the declared networks, including their frozen layers.
    A hybrid descriptor can have a different declaration in each child.
    """
    import torch

    defaults = {
        f"model.{name}.atomic_model.{path}".removesuffix("."): options
        for name, task in model.get("model_dict", {DEFAULT_TASK_KEY: model}).items()
        for path, options, _ in component_records(task)
        if options.get("precision") == "default"
    }
    if not defaults:
        return
    for key, tensor in state.items():
        if not key.endswith((".w", ".weight", ".adam_type_embedding")):
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
            continue
        path = key.rpartition(".")[0]
        while path and path not in defaults:
            path = path.rpartition(".")[0]
        if not path:
            continue
        if tensor.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"Invalid default precision at {key!r}: {tensor.dtype}.")
        precision = "float32" if tensor.dtype == torch.float32 else "float64"
        options = defaults[path]
        if options["precision"] not in ("default", precision):
            raise ValueError(f"Conflicting projection precisions at {key!r}.")
        options["precision"] = precision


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


def restore_definition(
    data: dict[str, Any], state: dict[str, Any], prefix: str
) -> TaskDefinition:
    """Restore recorded component settings and arrays before constructing a task.

    The expanded composition and hybrid descriptor lists have the same
    order as their registered modules. A switching potential places the
    learned descriptor first and its spline grid second.
    """
    definition = TaskDefinition.resolve(data, recorded=True)
    data = definition.components
    atomic = f"{prefix}atomic_model."
    task = prefix.removeprefix("model.").removesuffix(".")
    params = state.get("_extra_state", {}).get("model_params", {})
    saved = params.get("model_dict", {task: params}).get(task, {})
    # These settings belong to the archived weights. Training input
    # normalization strips private fields before initialization and restart.
    for field in ("_fixed_charge_spin", "_srtab_type_map"):
        if field in saved:
            data = {**data, field: saved[field]}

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
        saved_head = source.get("fitting_net", {})
        if saved_head.get("_zero_reference"):
            config = {**config, "fitting_net": {**fitting, "_zero_reference": True}}
        if (
            state.get("_extra_state", {}).get("model_version") == MODEL_VERSION
            and "vacuum_ref" in saved_head
        ):
            config = {**config, "_vacuum_ref": saved_head["vacuum_ref"]}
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
        data = {**learned, "use_srtab": table(1), "fitting_net": fitting}
    elif "models" in data:
        children = [
            {**child, "tab_file": table(index)}
            if child.get("type") == "pairtab"
            else term(child, index)
            for index, child in enumerate(data["models"])
        ]
        data = {**data, "models": children}
    else:
        data = term(data)
    return TaskDefinition(definition.record, data)


def _property_defaults(
    model: dict[str, Any], recorded: Mapping[str, Any], *, restart: bool = False
) -> None:
    """Resolve property statistics and warn once if an unrecorded mode is used.

    Resolve inline heads and ``name:level`` references in each script's own
    sharing scope. Restart inherits the recorded mode across repeated saves.
    Weight initialization uses the fresh training default for modern records.
    An explicit input setting always wins.
    """
    legacy = False

    def fitting(
        config: Mapping[str, Any], shared: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        head = config.get("fitting_net")
        if isinstance(head, str):
            head = shared.get(split_shared_reference(head)[0])
        if (
            isinstance(head, Mapping)
            and fitting_output_kind(head.get("type")) == "property"
        ):
            return head
        return None

    def visit(
        config: Mapping[str, Any],
        source: Mapping[str, Any],
        shared: Mapping[str, Any],
        archived: Mapping[str, Any],
    ) -> None:
        nonlocal legacy
        shared = config.get("shared_dict", shared)
        archived = source.get("shared_dict", archived)
        head = fitting(config, shared)
        saved_head = fitting(source, archived)
        if (
            isinstance(head, MutableMapping)
            and "distinguish_types" not in head
            and saved_head is not None
        ):
            if "distinguish_types" not in saved_head:
                head["distinguish_types"] = False
                legacy = True
            elif restart:
                head["distinguish_types"] = saved_head["distinguish_types"]
        # Tasks correspond by name, while a composition records its terms in
        # model order. User metadata can contain arbitrary keys and values.
        tasks = source.get("model_dict", {})
        for name, task in config.get("model_dict", {}).items():
            if name in tasks:
                visit(task, tasks[name], shared, archived)
        for child, saved in zip(
            config.get("models", ()), source.get("models", ()), strict=False
        ):
            visit(child, saved, shared, archived)

    visit(model, recorded, {}, {})
    if legacy:
        log.warning(
            "For property heads without a recorded distinguish_types setting, "
            "the default is False. These heads share output statistics across "
            "atom types."
        )


def resolve_property_defaults(model_params: dict[str, Any]) -> dict[str, Any]:
    """Resolve the defaults of a stored model definition in place.

    Property heads without a recorded statistics mode use a common distribution
    across all types. Fresh training scripts have their own constructor default.
    """
    _property_defaults(model_params, model_params)
    return model_params


def apply_checkpoint_defaults(
    model_params: dict[str, Any],
    checkpoint_model_params: Mapping[str, Any],
    *,
    restart: bool = False,
) -> dict[str, Any]:
    """Resolve omitted input settings before applying fresh training defaults.

    Restart retains the recorded property statistics mode. Initialization
    transfers weights and only needs the default for an unrecorded mode.
    """
    _property_defaults(model_params, checkpoint_model_params, restart=restart)
    if restart:
        branches = model_params.get("model_dict", {DEFAULT_TASK_KEY: model_params})
        saved = checkpoint_model_params.get(
            "model_dict", {DEFAULT_TASK_KEY: checkpoint_model_params}
        )
        for key, branch in branches.items():
            resolve_spin_protection(branch, saved.get(key))
    return model_params
