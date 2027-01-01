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
from deepmd.dpmodel.conditions import (
    frame_default_values,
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
from deepmd.dpmodel.elements.output_bias import (
    remap_preset_out_bias,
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
    import torch

log = logging.getLogger(__name__)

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
        if leaf is descriptor:
            for key, value in _embedding_defaults(kind).items():
                leaf.setdefault(key, deepcopy(value))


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
                descriptor["list"] = [
                    _hybrid_child(child) for child in descriptor["list"]
                ]
            elif "_slot_cutoff" not in descriptor:
                path = f"models[{index}]." if "models" in branch else ""
                raise ValueError(
                    f"Task {task!r} lacks {path}descriptor._slot_cutoff "
                    f"for the version {version} hybrid descriptor."
                )


def _record_elements(
    config: dict[str, Any],
    atomic: torch.nn.Module,
    elements: list[str],
) -> dict[str, Any]:
    """Record physical rows only. DeepSpin derives its virtual sites on construction."""
    count = len(elements)
    options = dict(config)
    if "type_map" in config:
        options["type_map"] = list(elements)
    if config.get("preset_out_bias"):
        options["preset_out_bias"] = remap_preset_out_bias(
            atomic.preset_out_bias, list(range(count))
        )
    excluded = [i for i in atomic.atom_exclude_types if i < count]
    pairs = [[i, j] for i, j in atomic.pair_exclude_types if max(i, j) < count]
    if excluded or config.get("atom_exclude_types"):
        options["atom_exclude_types"] = excluded
    if pairs or config.get("pair_exclude_types"):
        options["pair_exclude_types"] = pairs
    return options


def _network_options(
    config: dict[str, Any], component: torch.nn.Module
) -> dict[str, Any]:
    """Retain expert slots in bank order, independently of the type rows."""
    options = dict(config)
    if config.get("moe") is not None:
        options["moe"] = deepcopy(component.expert_options()["moe"])
    return options


def _record_descriptor(
    config: dict[str, Any], descriptor: torch.nn.Module, inherited_pairs: int
) -> dict[str, Any]:
    """Record the active slot policy and the descriptor's own pair exclusions."""
    if config.get("type") == "hybrid":
        return {
            **config,
            "_slot_cutoff": descriptor.slot_cutoff,
            "list": [
                _record_descriptor(_hybrid_child(child), leaf, inherited_pairs)
                for child, leaf in zip(
                    config["list"], descriptor.descrpt_list, strict=True
                )
            ],
        }
    options = _network_options(config, descriptor)
    default = descriptor.get_default_chg_spin()
    if default is not None or "default_chg_spin" in options:
        options["default_chg_spin"] = frame_default_values(default)
    # The persistent buffer supplies the prior, including its padding row.
    options.pop("periodic_prior", None)
    if config.get("exclude_types"):
        blocks = descriptor._environment_blocks()
        pairs = (blocks[0] if blocks else descriptor).exclude_types
        options["exclude_types"] = [list(pair) for pair in pairs[inherited_pairs:]]
    return options


def _record_learned(
    options: dict[str, Any], atomic: torch.nn.Module, *, virtual: bool = False
) -> None:
    """Record settings that follow the learned term, including its references."""
    inherited = len(atomic.pair_exclude_types) if virtual else 0
    options["descriptor"] = _record_descriptor(
        options["descriptor"], atomic.descriptor, inherited
    )
    fitting = atomic.fitting_net
    head = _network_options(options.get("fitting_net", {}), fitting)
    if fitting.output_kind == "property":
        head["distinguish_types"] = fitting.get_distinguish_types()
    if head.get("atom_ener"):
        head["atom_ener"] = fitting.atom_ener
        if fitting.zero_reference_mask and all(x is None for x in fitting.atom_ener):
            head["_zero_reference"] = True
    if head.get("scale") is not None:
        head["scale"] = to_numpy_array(fitting.scale).reshape(-1).tolist()
    if "vacuum_ref" in head or getattr(fitting, "vacuum_ref", False):
        head["vacuum_ref"] = fitting.vacuum_ref
    if head:
        options["fitting_net"] = head


def record_definition(model: torch.nn.Module, params: dict[str, Any]) -> dict[str, Any]:
    """Record the live task and each component in its own element order."""
    if "type_map" not in params:
        return params
    target = model.get_type_map()
    atomic = model.atomic_model
    params = _record_elements(params, atomic, target)
    if model.fixed_charge_spin is not None:
        params["_fixed_charge_spin"] = list(model.fixed_charge_spin)
    if params.get("spin"):
        spin = {**params["spin"], "use_spin": model.spin.use_spin.tolist()}
        if model.spin.virtual_scale is not None:
            spin["virtual_scale"] = model.spin.virtual_scale.tolist()
        params["spin"] = spin
        normalize_spin_scheme(params)
    info = params.get("info") or {}
    observed = atomic.observed_type
    if observed is None:
        observed = info.get("observed_type")
    if observed is not None:
        names = [name for name in observed if name in target]
        params["info"] = {**info, "observed_type": names}
    if "models" in params:
        children = []
        for config, child in zip(params["models"], atomic.models, strict=True):
            elements = child.get_type_map()
            config = _record_elements(config, child, elements)
            if elements != target:
                config["type_map"] = list(elements)
            if "descriptor" in config:
                _record_learned(config, child)
            children.append(config)
        params["models"] = children
    elif "descriptor" in params and hasattr(atomic, "models"):
        # Switches and short-range bridges keep the learned term first.
        learned, short_range = atomic.models
        if "use_srtab" in params and short_range.get_type_map() != target:
            params["_srtab_type_map"] = list(short_range.get_type_map())
        _record_learned(params, learned)
    elif "descriptor" in params:
        _record_learned(params, atomic, virtual=atomic.get_type_map() != target)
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
