# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve task-specific network settings and pretraining overrides."""

from __future__ import (
    annotations,
)

import logging
from collections.abc import (
    Collection,
    Mapping,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from dargs import (
    Argument,
)
from dargs.dargs import (
    ArgumentError,
)

from deepmd.config.arguments.descriptor import (
    descrpt_args_plugin,
    descrpt_variant_type_args,
)
from deepmd.config.arguments.fitting import (
    fitting_args_plugin,
)
from deepmd.config.multi_task import (
    case_indices,
    shared_finetune_groups,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.elements.type_map import (
    get_index_between_two_maps,
    map_atom_exclude_types,
    map_pair_exclude_types,
    resolve_atom_ener,
)
from deepmd.dpmodel.nn.expert_route import (
    element_names,
)
from deepmd.dpmodel.spin import (
    spin_selection,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "FinetuneRuleItem",
    "finetune_sharing",
    "inherit_task",
    "learned_parts",
    "warn_configuration_mismatch_during_finetune",
    "warn_descriptor_config_differences",
]

log = logging.getLogger(__name__)

_IGNORED_DESCRIPTOR_KEYS = frozenset({"trainable", "moe"})
_RUNTIME_DESCRIPTOR_KEYS = frozenset({"seed", "use_amp"})
_MISSING = object()
_MAX_DESCRIPTOR_CONFIG_DIFFS = 20
_MAX_CONFIG_VALUE_LENGTH = 200


def finetune_sharing(
    models: Mapping[str, Any],
    rules: Mapping[str, Any] | None,
    groups: dict[str, Any] | None,
    *,
    fresh_long_range: Collection[str],
) -> dict[str, Any] | None:
    """Resolve the source of each shared readout after branch transfers.

    An inherited readout supplies the network regardless of task order.
    Only the transient binding order changes. The optimizer, sampler and
    checkpoint retain their original task and group order.
    """
    if not rules or not groups:
        return groups
    bindings = groups.copy()
    for name, inherited, fresh in shared_finetune_groups(
        rules, groups, fresh_long_range=fresh_long_range
    ):
        group = groups[name]
        links = group["links"]
        if inherited and links[0]["model_key"] in fresh:
            bindings[name] = {
                **group,
                "links": sorted(links, key=lambda item: item["model_key"] in fresh),
            }
        # Case codes belong to the task's local fitting. Its long-range
        # module reads the same code, even when only that module is new.
        if links[0]["shared_type"] != "fitting_net":
            continue
        fitting = models[fresh[0]].get_fitting_net()
        dimension = getattr(fitting, "dim_case_embd", 0)
        if not dimension:
            continue
        codes = [
            to_numpy_array(models[key].get_fitting_net().case_embd).tolist()
            for key in inherited
        ]
        if len(fresh) == 1:
            # A single new task may keep its initial code, including the
            # zero vector, only if no inherited task uses it.
            code = to_numpy_array(fitting.case_embd).tolist()
            if code not in codes:
                continue
        for key, index in case_indices(fresh, dimension, inherited=codes).items():
            models[key].set_case_embd(index)
    return bindings


def _format_config_value(value: Any) -> str:
    text = repr(value)
    if len(text) > _MAX_CONFIG_VALUE_LENGTH:
        text = text[: _MAX_CONFIG_VALUE_LENGTH - 3] + "..."
    return text


def _excluded_pairs(
    pairs: list[tuple[int, int]] | None, indices: list[int] | None = None
) -> list[list[int]]:
    """Express undirected excluded pairs in target type order for comparison."""
    if not pairs:
        return []
    if indices is not None:
        pairs = map_pair_exclude_types(pairs, indices)
    unique = {tuple(sorted(pair)) for pair in pairs}
    return [list(pair) for pair in sorted(unique)]


def _iter_descriptor_config_differences(
    input_config: Any,
    pretrained_config: Any,
    prefix: str = "",
    *,
    ignored_keys: frozenset[str],
    indices: list[int] | None,
) -> list[tuple[str, Any, Any]]:
    differences: list[tuple[str, Any, Any]] = []
    if isinstance(input_config, Mapping) and isinstance(pretrained_config, Mapping):
        keys = sorted(set(input_config) | set(pretrained_config))
        for key in keys:
            if key in ignored_keys:
                continue
            key_path = f"{prefix}.{key}" if prefix else str(key)
            if key == "exclude_types":
                target = _excluded_pairs(input_config.get(key))
                source = _excluded_pairs(pretrained_config.get(key), indices)
                if target != source:
                    differences.append((key_path, target, source))
            elif key not in input_config:
                differences.append((key_path, _MISSING, pretrained_config[key]))
            elif key not in pretrained_config:
                differences.append((key_path, input_config[key], _MISSING))
            else:
                differences.extend(
                    _iter_descriptor_config_differences(
                        input_config[key],
                        pretrained_config[key],
                        key_path,
                        ignored_keys=ignored_keys,
                        indices=indices,
                    )
                )
        return differences
    if (
        isinstance(input_config, list)
        and isinstance(pretrained_config, list)
        and len(input_config) == len(pretrained_config)
        and all(isinstance(value, Mapping) for value in input_config)
        and all(isinstance(value, Mapping) for value in pretrained_config)
    ):
        for index, (input_item, pretrained_item) in enumerate(
            zip(input_config, pretrained_config, strict=True)
        ):
            differences.extend(
                _iter_descriptor_config_differences(
                    input_item,
                    pretrained_item,
                    f"{prefix}[{index}]",
                    ignored_keys=ignored_keys,
                    indices=indices,
                )
            )
        return differences
    if input_config != pretrained_config:
        return [(prefix, input_config, pretrained_config)]
    return differences


def _descriptor_config_differences(
    input_descriptor: Mapping[str, Any],
    pretrained_descriptor: Mapping[str, Any],
    *,
    ignored_keys: frozenset[str],
    indices: list[int] | None = None,
) -> list[tuple[str, Any, Any]]:
    """Return meaningful descriptor differences, ignoring implicit defaults."""
    if indices is None and input_descriptor == pretrained_descriptor:
        return []
    schema = Argument("descriptor", dict, sub_variants=[descrpt_variant_type_args()])
    try:
        target = schema.normalize_value(input_descriptor, trim_pattern="_*")
        source = schema.normalize_value(pretrained_descriptor, trim_pattern="_*")
    except ArgumentError:
        # A partial descriptor can be replaced by --use-pretrain-script.
        # Compare both raw definitions when either lacks a variant tag.
        target, source = input_descriptor, pretrained_descriptor
    return _iter_descriptor_config_differences(
        target,
        source,
        ignored_keys=ignored_keys,
        indices=indices,
    )


def _format_descriptor_differences(
    differences: list[tuple[str, Any, Any]],
    *,
    overwrite: bool,
) -> str:
    lines = []
    shown = differences[:_MAX_DESCRIPTOR_CONFIG_DIFFS]
    for key, input_value, pretrained_value in shown:
        input_text = (
            "(missing)"
            if input_value is _MISSING
            else _format_config_value(input_value)
        )
        pretrained_text = (
            "(missing)"
            if pretrained_value is _MISSING
            else _format_config_value(pretrained_value)
        )
        if overwrite:
            lines.append(f"  {key}: {input_text} -> {pretrained_text}")
        else:
            lines.append(f"  {key}: input={input_text}, pretrained={pretrained_text}")
    remaining = len(differences) - len(shown)
    if remaining > 0:
        lines.append(f"  ... and {remaining} more difference(s)")
    return "\n".join(lines)


def warn_descriptor_config_differences(
    input_descriptor: Mapping[str, Any],
    pretrained_descriptor: Mapping[str, Any],
    model_branch: str = "Default",
) -> None:
    """Warn when ``--use-pretrain-script`` overwrites descriptor config."""
    # A partial override has no defaults of its own. Only explicit fields
    # can be overwritten by the inherited network.
    if "type" not in input_descriptor:
        pretrained_descriptor = {
            key: pretrained_descriptor[key]
            for key in input_descriptor
            if key in pretrained_descriptor
        }
    differences = _descriptor_config_differences(
        input_descriptor,
        pretrained_descriptor,
        ignored_keys=_IGNORED_DESCRIPTOR_KEYS | {"exclude_types"},
    )
    if not differences:
        return
    log.warning(
        "Descriptor configuration in input.json differs from pretrained model "
        f"(branch '{model_branch}'). The following settings will be overwritten:\n"
        + _format_descriptor_differences(differences, overwrite=True)
    )


def warn_configuration_mismatch_during_finetune(
    input_descriptor: Mapping[str, Any],
    pretrained_descriptor: Mapping[str, Any],
    model_branch: str = "Default",
    *,
    indices: list[int] | None = None,
    inherited: bool = False,
    path: str = "descriptor",
) -> None:
    """Warn about descriptor changes that may affect pretrained weight reuse."""
    ignored_keys = _IGNORED_DESCRIPTOR_KEYS | _RUNTIME_DESCRIPTOR_KEYS
    if inherited:
        ignored_keys |= {"exclude_types"}
    differences = _descriptor_config_differences(
        input_descriptor,
        pretrained_descriptor,
        ignored_keys=ignored_keys,
        indices=indices,
    )
    if not differences:
        return
    if path != "descriptor":
        differences = [(f"{path}.{key}", a, b) for key, a, b in differences]
    log.warning(
        "Descriptor configuration mismatch detected between input.json and "
        f"pretrained model (branch '{model_branch}'). Loading may reinitialize, "
        "skip or reject incompatible descriptor parameters.\n"
        + _format_descriptor_differences(differences, overwrite=False)
    )


def _validate_native_spin_finetune(
    target_config: Mapping[str, Any],
    pretrained_config: Mapping[str, Any],
) -> bool:
    """Validate spin transfer and report whether a spin-free source needs conversion."""
    target = spin_selection(target_config)
    if target is None or target.mode is None:
        return False

    pretrained = spin_selection(pretrained_config)
    if pretrained is None:
        if target_config["type_map"] != pretrained_config["type_map"]:
            raise ValueError(
                "Spin-free to native-spin fine-tuning requires identical ordered "
                f"type maps: pretrained={pretrained_config['type_map']}, "
                f"target={target_config['type_map']}."
            )
        return True
    if pretrained.mode is None:
        raise ValueError(
            "Native-spin fine-tuning requires a spin-free or native-spin "
            "pretrained model."
        )
    if pretrained.elements and pretrained.elements != target.elements:
        raise ValueError(
            "Changing the active magnetic element set during native-spin "
            f"fine-tuning is not supported: pretrained={sorted(pretrained.elements)}, "
            f"target={sorted(target.elements)}."
        )
    return False


def learned_parts(model: torch.nn.Module) -> dict[str, DPAtomicModel]:
    """Index learned atomic models by their state dictionary prefixes."""
    return {
        f"{name}.": part
        for name, part in model.named_modules()
        if isinstance(part, DPAtomicModel)
    }


def _learned_models(model: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Index descriptor-bearing models by their configuration path."""
    if model.get("type") == "linear_ener":
        return {
            f"models[{i}].descriptor": part
            for i, part in enumerate(model["models"])
            if "descriptor" in part
        }
    return {"descriptor": model} if "descriptor" in model else {}


def _learned_model_config(
    model: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Find the unique descriptor-bearing part of a plain or composed model."""
    learned = _learned_models(model)
    return next(iter(learned.values())) if len(learned) == 1 else None


def _inherit_default_chg_spin(
    target: dict[str, Any], pretrained: Mapping[str, Any]
) -> None:
    """Take the pretrained default charge/spin condition unless the target sets one.

    Only a target descriptor with the charge/spin embedding takes it; every
    descriptor with ``add_chg_spin_ebd`` also accepts ``default_chg_spin``.
    """
    target_learned = _learned_model_config(target)
    source_learned = _learned_model_config(pretrained)
    if target_learned is None or source_learned is None:
        return
    default = source_learned["descriptor"].get("default_chg_spin")
    descriptor = target_learned["descriptor"]
    if (
        default is not None
        and descriptor.get("add_chg_spin_ebd")
        and descriptor.get("default_chg_spin") is None
    ):
        descriptor["default_chg_spin"] = list(default)


def _inherit_native_spin_fitting_widths(
    target: dict[str, Any], pretrained: Mapping[str, Any]
) -> None:
    """Resolve automatic target widths against the pretrained fitting layout."""
    target_learned = _learned_model_config(target)
    source_learned = _learned_model_config(pretrained)
    if target_learned is None or source_learned is None:
        return
    descriptor_schema = descrpt_args_plugin.get_argument("dpa4c")
    fitting_schema = fitting_args_plugin.get_argument("dpa4_ener")
    descriptor_types = {descriptor_schema.name, *descriptor_schema.alias}
    glu_types = {fitting_schema.name, *fitting_schema.alias}
    fitting = target_learned.get("fitting_net", {})
    source_fitting = source_learned.get("fitting_net", {})
    if (
        target_learned["descriptor"].get("type") not in descriptor_types
        or source_learned["descriptor"].get("type") not in descriptor_types
        or fitting.get("type") not in glu_types
        or source_fitting.get("type") not in glu_types
    ):
        return
    neuron = fitting_schema.normalize_value(fitting).get("neuron")
    target_widths = [0] if neuron is None else list(neuron)
    if 0 not in target_widths:
        return
    source_fitting = fitting_schema.normalize_value(source_fitting)
    source_neuron = source_fitting.get("neuron")
    source_widths = [0] if source_neuron is None else list(source_neuron)
    if len(target_widths) != len(source_widths):
        raise ValueError(
            "Automatic native-spin fitting widths require matching layer counts: "
            f"pretrained={len(source_widths)}, target={len(target_widths)}."
        )
    if 0 in source_widths:
        from deepmd.dpmodel.descriptor.dpa4c import (
            DescrptDPA4C,
        )
        from deepmd.dpmodel.fitting.dpa4_ener import (
            _resolve_auto_neuron,
        )

        descriptor_params = descriptor_schema.normalize_value(
            source_learned["descriptor"]
        )
        descriptor_params.pop("type")
        type_map = source_learned.get("type_map", pretrained["type_map"])
        descriptor_params.update(ntypes=len(type_map), type_map=list(type_map))
        descriptor = DescrptDPA4C(**descriptor_params)
        source_widths = _resolve_auto_neuron(
            source_widths,
            dim_descrpt=descriptor.get_dim_out(),
            numb_fparam=source_fitting.get("numb_fparam", 0),
            numb_aparam=source_fitting.get("numb_aparam", 0),
            dim_case_embd=source_fitting.get("dim_case_embd", 0),
            case_film_embd=source_fitting.get("case_film_embd", False),
            use_aparam_as_mask=source_fitting.get("use_aparam_as_mask", False),
        )
    for alias in fitting_schema.sub_fields["neuron"].alias:
        fitting.pop(alias, None)
    fitting["neuron"] = [
        source_width if target_width == 0 else target_width
        for source_width, target_width in zip(source_widths, target_widths, strict=True)
    ]


@dataclass
class FinetuneRuleItem:
    """Transfer policy and element mapping from one source head to one task.

    A matching task without an explicit head retains its readout statistics.
    A fresh readout may retain the selected descriptor's task increments
    when the descriptor serves as a frozen feature extractor.
    """

    source_types: list[str]
    type_map: list[str]
    model_branch: str = "Default"
    random_fitting: bool = False
    resuming: bool = False
    convert_to_native_spin: bool = False
    inherit_descriptor: bool = False
    preserve_descriptor_task: bool = False
    indices: list[int] | None = field(init=False, default=None)
    has_new_type: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.source_types != self.type_map:
            self.indices, self.has_new_type = get_index_between_two_maps(
                self.source_types, self.type_map
            )

    def warn_config_mismatch(
        self, target: Mapping[str, Any], pretrained: Mapping[str, Any]
    ) -> None:
        """Compare the resolved task with its selected pretrained branch."""
        sources = _learned_models(pretrained)
        targets = _learned_models(target)
        # A single learned network may move into or out of a composition.
        # Multiple networks transfer weights by matching component paths.
        if len(sources) == len(targets) == 1:
            sources = {next(iter(targets)): next(iter(sources.values()))}
        for path, dest in targets.items():
            if path not in sources:
                continue
            source = sources[path]
            warn_configuration_mismatch_during_finetune(
                dest["descriptor"],
                source["descriptor"],
                self.model_branch,
                indices=self._descriptor_mapping(source, dest),
                inherited=self.inherit_descriptor,
                path=path,
            )

    def _descriptor_mapping(
        self, source: Mapping[str, Any], target: Mapping[str, Any]
    ) -> list[int] | None:
        """Resolve exclusions in the element order of the learned child."""
        old = source.get("type_map", self.source_types)
        new = target.get("type_map", self.type_map)
        if self.inherit_descriptor or old == new:
            return None
        if old == self.source_types and new == self.type_map:
            return self.indices
        return get_index_between_two_maps(old, new)[0]


def _inherit_network(
    region: str,
    network: dict[str, Any],
    target: dict[str, Any],
    rule: FinetuneRuleItem,
) -> dict[str, Any]:
    """Apply the target task's type map and overrides to a copy of a network."""
    if network.get("type") == "hybrid":
        children = target.get("list", ())
        for index, child in enumerate(network["list"]):
            options = children[index] if index < len(children) else {}
            _inherit_network(region, child, options, rule)
        return network

    # A new task keeps its own fitting configuration but can still share
    # the pretrained element banks. Their slots follow the source weights.
    fresh = region == "fitting_net" and rule.random_fitting
    moe = network.get("moe")
    bank = target.get("moe") if fresh else moe
    indices = rule.indices
    if indices is not None and moe is not None and bank is not None:
        if bank.get("element", True) is True:
            elements = element_names(moe.get("element", True), rule.source_types)
            if elements:
                bank["element"] = elements
    if fresh:
        return target

    if "trainable" in network or "trainable" in target:
        network["trainable"] = target.get("trainable", True)
    if region == "descriptor" and target.get("default_chg_spin") is not None:
        network["default_chg_spin"] = target["default_chg_spin"]

    if moe is None and target.get("moe") is not None:
        network["moe"] = target["moe"]

    # Explicit exclusions, including an empty list, use target indices.
    # Only inherited indices refer to the type map of the pretrained model.
    if "exclude_types" in target:
        network["exclude_types"] = target["exclude_types"]
    elif indices is not None and network.get("exclude_types"):
        excluded = network["exclude_types"]
        if region == "descriptor":
            network["exclude_types"] = [
                list(pair) for pair in map_pair_exclude_types(excluded, indices)
            ]
        else:
            network["exclude_types"] = map_atom_exclude_types(excluded, indices)

    if region == "fitting_net":
        if "atom_ener" in network or "atom_ener" in target:
            network["atom_ener"] = resolve_atom_ener(
                network.get("atom_ener"), target, rule.type_map, indices
            )
        scale = network.get("scale")
        if isinstance(scale, float):
            scale = [scale] * len(rule.source_types)
        if indices is not None and isinstance(scale, list) and scale:
            network["scale"] = [
                scale[i] if 0 <= i < len(scale) else 1.0 for i in indices
            ]
    return network


def inherit_task(
    target: dict[str, Any],
    source: dict[str, Any],
    *,
    task: str,
    head: str,
    random_fitting: bool,
    resuming: bool,
    change_model_params: bool,
    preserve_descriptor_task: bool,
) -> FinetuneRuleItem:
    """Apply the selected head's settings to an independently owned target."""
    convert = _validate_native_spin_finetune(target, source)
    rule = FinetuneRuleItem(
        source_types=source["type_map"],
        type_map=target["type_map"],
        model_branch=head,
        random_fitting=random_fitting,
        resuming=resuming and not convert,
        convert_to_native_spin=convert,
        inherit_descriptor=change_model_params,
        preserve_descriptor_task=preserve_descriptor_task,
    )
    if random_fitting:
        log.warning(
            "Task '%s' uses RANDOM fitting with the descriptor from branch '%s'. "
            "Training statistics determine the output bias.",
            task,
            head,
        )
    if change_model_params:
        _inherit_model(target, source, rule)
        log.info("Applying pretrained branch '%s' settings to task '%s'.", head, task)
    else:
        _inherit_default_chg_spin(target, source)
    if convert and not random_fitting:
        _inherit_native_spin_fitting_widths(target, source)
    return rule


def _inherit_model(
    target: dict[str, Any], source: dict[str, Any], rule: FinetuneRuleItem
) -> None:
    """Copy only the networks that supply the target's architecture."""
    for region in ("descriptor", "fitting_net"):
        network = source.get(region)
        if network is None and (region == "descriptor" or not rule.random_fitting):
            raise ValueError(
                f"Cannot use --use-pretrain-script without {region!r} in the "
                "pretrained model definition."
            )
        overrides = target.get(region, {})
        target[region] = _inherit_network(
            region, deepcopy(network or {}), overrides, rule
        )
        if region == "descriptor" and overrides:
            warn_descriptor_config_differences(
                overrides, target[region], rule.model_branch
            )
    if not rule.random_fitting and "long_range" in source:
        # The long-range module accompanies the fitting and takes the
        # trainability settings of the target task.
        long_range = deepcopy(source["long_range"])
        overrides = target.get("long_range", {})
        for part in ("charge_net", "kernel"):
            long_range.setdefault(part, {})["trainable"] = overrides.get(part, {}).get(
                "trainable", True
            )
        target["long_range"] = long_range
