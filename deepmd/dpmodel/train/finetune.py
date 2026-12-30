# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections.abc import (
    Collection,
    Mapping,
)
from copy import (
    deepcopy,
)
from functools import (
    cached_property,
)
from typing import (
    Any,
)

from deepmd.config.branches import (
    get_model_dict,
)
from deepmd.config.multi_task import (
    case_indices,
    shared_finetune_groups,
)
from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_atom_exclude_types,
    map_pair_exclude_types,
    resolve_atom_ener,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.expert_route import (
    element_names,
)
from deepmd.dpmodel.spin import (
    spin_selection,
)

__all__ = [
    "FinetuneRuleBuilder",
    "FinetuneRuleItem",
    "finetune_sharing",
    "get_finetune_rule_single",
    "get_finetune_rules_from_model_params",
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


def _infer_synthetic_type_count(descriptor: Mapping[str, Any]) -> int:
    """Infer a safe type count for descriptor-only normalization.

    The real model ``type_map`` is not available at every finetune warning call
    site. Use descriptor fields that explicitly encode per-type lists to avoid
    normalizing a 3+-type descriptor against the historical two-type stub. This
    is still a best-effort normalization helper: intentional type-map changes
    may still show up in type-count-dependent fields such as ``sel``.
    """
    type_count = 2
    for key in ("sel", "sel_a", "sel_r"):
        value = descriptor.get(key)
        if isinstance(value, list) and all(isinstance(item, int) for item in value):
            type_count = max(type_count, len(value))
    exclude_types = descriptor.get("exclude_types")
    if isinstance(exclude_types, list):
        for pair in exclude_types:
            if (
                isinstance(pair, list)
                and len(pair) == 2
                and all(isinstance(item, int) for item in pair)
            ):
                type_count = max(type_count, pair[0] + 1, pair[1] + 1)
    return type_count


def _infer_synthetic_type_map(descriptor: Mapping[str, Any]) -> list[str]:
    """Infer a type map for descriptor-only normalization.

    The elements that the descriptor names (``moe.element``) are types of its
    model; placeholder names fill the map up to the inferred type count.
    """
    moe = descriptor.get("moe")
    element = moe.get("element") if isinstance(moe, Mapping) else None
    named = [str(name) for name in element] if isinstance(element, list) else []
    filler = _infer_synthetic_type_count(descriptor) - len(named)
    return [*named, *(f"Type{ii}" for ii in range(max(filler, 0)))]


def _normalize_descriptor_for_compare(
    descriptor: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Normalize a descriptor config so implicit defaults do not warn."""
    from deepmd.utils.argcheck import (
        normalize,
    )

    config = {
        "model": {
            "descriptor": deepcopy(dict(descriptor)),
            "fitting_net": {"neuron": [240, 240, 240]},
            "type_map": _infer_synthetic_type_map(descriptor),
        },
        "training": {"training_data": {"systems": ["fake"]}, "numb_steps": 100},
    }
    return normalize(config, multi_task=False)["model"]["descriptor"]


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
    input_descriptor_cmp: Mapping[str, Any] = input_descriptor
    pretrained_descriptor_cmp: Mapping[str, Any] = pretrained_descriptor
    try:
        input_descriptor_cmp = _normalize_descriptor_for_compare(input_descriptor)
        pretrained_descriptor_cmp = _normalize_descriptor_for_compare(
            pretrained_descriptor
        )
    except Exception:
        # Some in-flight or legacy descriptor schemas may not be normalizable with
        # the minimal synthetic config above. If either side fails, compare raw
        # descriptor against raw descriptor; mixing normalized and raw values would
        # report implicit defaults as spurious differences.
        input_descriptor_cmp = input_descriptor
        pretrained_descriptor_cmp = pretrained_descriptor
    return _iter_descriptor_config_differences(
        input_descriptor_cmp,
        pretrained_descriptor_cmp,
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
    from deepmd.utils.argcheck import (
        descrpt_args_plugin,
        fitting_args_plugin,
    )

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


class FinetuneRuleItem:
    def __init__(
        self,
        p_type_map: list[str],
        type_map: list[str],
        model_branch: str = "Default",
        random_fitting: bool = False,
        resuming: bool = False,
        convert_to_native_spin: bool = False,
        inherit_descriptor: bool = False,
    ) -> None:
        """
        The rules for fine-tuning the model from pretrained model.

        Parameters
        ----------
        p_type_map
            The type map from the pretrained model.
        type_map
            The newly defined type map.
        model_branch
            From which branch the model should be fine-tuned.
        random_fitting
            If true, the fitting net will be randomly initialized instead of inherit from the pretrained model.
        resuming
            If true, the model will just resume from model_branch without fine-tuning.
        convert_to_native_spin
            If true, initialize the native-spin model from a spin-free branch.
        inherit_descriptor
            Whether the pretrained script supplies the descriptor with target overrides.
        """
        self.p_type_map = p_type_map
        self.type_map = type_map
        self.model_branch = model_branch
        self.random_fitting = random_fitting
        # RANDOM starts a new task in both components. A fresh fitting can
        # also read the complete descriptor of an existing task.
        self.reset_descriptor_task = random_fitting
        self.resuming = resuming
        self.convert_to_native_spin = convert_to_native_spin
        self.inherit_descriptor = inherit_descriptor
        self.update_type = self.p_type_map != self.type_map

    def warn_config_mismatch(
        self, target: Mapping[str, Any], pretrained: Mapping[str, Any]
    ) -> None:
        """Compare the resolved task with its selected pretrained branch."""
        if "model_dict" in pretrained:
            pretrained = pretrained["model_dict"][self.model_branch]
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
        old = source.get("type_map", self.p_type_map)
        new = target.get("type_map", self.type_map)
        if self.inherit_descriptor or old == new:
            return None
        if old == self.p_type_map and new == self.type_map:
            return self.get_index_mapping()
        return get_index_between_two_maps(old, new)[0]

    @cached_property
    def _type_mapping(self) -> tuple[list[int], bool]:
        """Resolve the task mapping and report unseen elements once per rule."""
        return get_index_between_two_maps(self.p_type_map, self.type_map)

    def get_index_mapping(self) -> list[int]:
        """Returns the mapping index of newly defined types to those in the pretrained model."""
        return self._type_mapping[0].copy()

    def get_has_new_type(self) -> bool:
        """Returns whether there are unseen types in the new type_map."""
        return self._type_mapping[1]

    def get_model_branch(self) -> str:
        """Returns the chosen model branch."""
        return self.model_branch

    def get_random_fitting(self) -> bool:
        """Returns whether to use random fitting."""
        return self.random_fitting

    def get_resuming(self) -> bool:
        """Returns whether to only do resuming."""
        return self.resuming

    def get_update_type(self) -> bool:
        """Returns whether to update the type related params when loading from pretrained model with redundant types."""
        return self.update_type

    def get_pretrained_tmap(self) -> list[str]:
        """Returns the type map in the pretrained model."""
        return self.p_type_map

    def get_finetune_tmap(self) -> list[str]:
        """Returns the type map in the fine-tuned model."""
        return self.type_map


def _inherit_network(
    region: str,
    network: dict[str, Any],
    target: dict[str, Any],
    rule: FinetuneRuleItem,
    indices: list[int] | None,
) -> dict[str, Any]:
    """Apply the target task's type map and overrides to a copy of a network."""
    if network.get("type") == "hybrid":
        children = target.get("list", ())
        for index, child in enumerate(network["list"]):
            options = children[index] if index < len(children) else {}
            _inherit_network(region, child, options, rule, indices)
        return network

    # A new task keeps its own fitting configuration but can still share
    # the pretrained element banks. Their slots follow the source weights.
    fresh = region == "fitting_net" and rule.get_random_fitting()
    moe = network.get("moe")
    bank = target.get("moe") if fresh else moe
    source_types = rule.get_pretrained_tmap()
    if indices is not None and moe is not None and bank is not None:
        if bank.get("element", True) is True:
            elements = element_names(moe.get("element", True), source_types)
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
                network.get("atom_ener"), target, rule.get_finetune_tmap(), indices
            )
        scale = network.get("scale")
        if isinstance(scale, float):
            scale = [scale] * len(source_types)
        if indices is not None and isinstance(scale, list) and scale:
            network["scale"] = [
                scale[i] if 0 <= i < len(scale) else 1.0 for i in indices
            ]
    return network


class FinetuneRuleBuilder:
    """Build fine-tuning rules from model definitions and branch selections.

    The training source provides the pretrained model parameters. The trainer
    applies these rules when copying weights.
    """

    def __init__(
        self,
        pretrained_model_params: dict[str, Any],
        target_model_config: dict[str, Any],
        *,
        model_branch: str = "",
        change_model_params: bool = True,
        default_branch: str = "Default",
        multitask_branch_error: str | None = None,
        missing_model_params_error: str | None = None,
    ) -> None:
        self.pretrained_model_params = pretrained_model_params
        self.target_model_config = target_model_config
        self.model_branch = model_branch
        self.change_model_params = change_model_params
        self.default_branch = default_branch
        self.multitask_branch_error = multitask_branch_error or (
            "Multi-task fine-tuning does not support command-line branch "
            "selection. Define 'finetune_head' in each model branch."
        )
        self.missing_model_params_error = missing_model_params_error or (
            "Cannot use --use-pretrain-script: the pretrained model does not "
            "contain full model params."
        )

    @property
    def target_is_multitask(self) -> bool:
        """Whether the target model config is multi-task."""
        return "model_dict" in self.target_model_config

    @property
    def pretrained_is_multitask(self) -> bool:
        """Whether the pretrained model params are multi-task."""
        return "model_dict" in self.pretrained_model_params

    @property
    def pretrained_task(self) -> str | None:
        """Name of the task of a single-task pretrained model, if it has one."""
        if self.pretrained_is_multitask:
            return None
        return self.pretrained_model_params.get("task")

    def build(self) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
        """Return updated target model config and fine-tuning rules."""
        model_config = deepcopy(self.target_model_config)
        finetune_links: dict[str, FinetuneRuleItem] = {}

        if not self.target_is_multitask:
            model_branch = self.model_branch
            if model_branch == "" and "finetune_head" in model_config:
                model_branch = model_config["finetune_head"]
            model_config, finetune_rule = self.build_single_rule(
                model_config,
                model_branch=self.default_branch,
                model_branch_from=model_branch,
            )
            finetune_links[self.default_branch] = finetune_rule
            return model_config, finetune_links

        if self.model_branch != "":
            raise ValueError(self.multitask_branch_error)

        pretrained_keys = self._pretrained_keys()
        pretrained_aliases = self._pretrained_aliases()
        for model_key in model_config["model_dict"]:
            target_branch = model_config["model_dict"][model_key]
            resuming = False
            if (
                "finetune_head" in target_branch
                and target_branch["finetune_head"] != "RANDOM"
            ):
                model_branch_from = target_branch["finetune_head"]
                if model_branch_from not in pretrained_aliases:
                    raise ValueError(
                        f"'{model_branch_from}' head chosen to finetune does not "
                        "exist in the pretrained model. Available heads are: "
                        f"{pretrained_keys}"
                    )
            elif "finetune_head" not in target_branch and model_key in pretrained_keys:
                model_branch_from = model_key
                resuming = True
            else:
                model_branch_from = "RANDOM"

            model_config["model_dict"][model_key], finetune_rule = (
                self.build_single_rule(
                    target_branch,
                    model_branch=model_key,
                    model_branch_from=model_branch_from,
                )
            )
            finetune_rule.resuming = (
                resuming and not finetune_rule.convert_to_native_spin
            )
            finetune_links[model_key] = finetune_rule
        return model_config, finetune_links

    def build_single_rule(
        self,
        single_param_target: dict[str, Any],
        *,
        model_branch: str = "Default",
        model_branch_from: str = "",
    ) -> tuple[dict[str, Any], FinetuneRuleItem]:
        """Build a fine-tuning rule for one target branch."""
        single_config = deepcopy(single_param_target)
        new_fitting = False
        model_branch_chosen = self.default_branch

        if not self.pretrained_is_multitask:
            names = self._pretrained_keys()
            if model_branch_from not in ("", "RANDOM", *names):
                expected = " or ".join(map(repr, names))
                raise ValueError(
                    "Single-task pretrained models only provide the "
                    f"{expected} branch, got {model_branch_from!r}."
                )
            single_config_chosen = deepcopy(self.pretrained_model_params)
            if model_branch_from == "RANDOM":
                new_fitting = True
        else:
            model_dict_params = self.pretrained_model_params["model_dict"]
            if model_branch_from in ["", "RANDOM"]:
                model_branch_chosen = next(iter(model_dict_params))
                new_fitting = True
                log.warning(
                    "The fitting net will be re-initialized instead of using the "
                    "pretrained fitting net. The bias_adjust_mode will be "
                    "set-by-statistic."
                )
            else:
                model_branch_chosen = model_branch_from
            model_alias_dict, _ = get_model_dict(model_dict_params)
            if model_branch_chosen not in model_alias_dict:
                raise ValueError(
                    f"No model branch or alias named '{model_branch_chosen}'. "
                    f"Available branches are {list(model_dict_params)}."
                )
            model_branch_chosen = model_alias_dict[model_branch_chosen]
            single_config_chosen = deepcopy(model_dict_params[model_branch_chosen])

        convert_to_native_spin = _validate_native_spin_finetune(
            single_config, single_config_chosen
        )

        old_type_map = single_config_chosen["type_map"]
        new_type_map = single_config["type_map"]
        finetune_rule = FinetuneRuleItem(
            p_type_map=old_type_map,
            type_map=new_type_map,
            model_branch=model_branch_chosen,
            random_fitting=new_fitting,
            convert_to_native_spin=convert_to_native_spin,
            inherit_descriptor=self.change_model_params,
        )
        if self.change_model_params:
            self._apply_pretrained_model_params(
                single_config,
                single_config_chosen,
                model_branch=model_branch,
                rule=finetune_rule,
            )
        else:
            _inherit_default_chg_spin(single_config, single_config_chosen)
        if convert_to_native_spin and not new_fitting:
            _inherit_native_spin_fitting_widths(single_config, single_config_chosen)
        return single_config, finetune_rule

    def _apply_pretrained_model_params(
        self,
        single_config: dict[str, Any],
        pretrained_config: dict[str, Any],
        *,
        model_branch: str,
        rule: FinetuneRuleItem,
    ) -> None:
        random_fitting = rule.get_random_fitting()
        indices = rule.get_index_mapping() if rule.get_update_type() else None
        for region in ("descriptor", "fitting_net"):
            source = pretrained_config.get(region)
            if source is None and (region == "descriptor" or not random_fitting):
                raise ValueError(self.missing_model_params_error)
            target = single_config.get(region, {})
            network = _inherit_network(region, source or {}, target, rule, indices)
            if region == "descriptor" and target:
                warn_descriptor_config_differences(
                    target, network, rule.get_model_branch()
                )
            single_config[region] = network
        # The long-range module accompanies the fitting and takes the
        # trainability settings of the target task.
        if not random_fitting and "long_range" in pretrained_config:
            long_range = pretrained_config["long_range"]
            target = single_config.get("long_range", {})
            for part in ("charge_net", "kernel"):
                long_range.setdefault(part, {})["trainable"] = target.get(part, {}).get(
                    "trainable", True
                )
            single_config["long_range"] = long_range
        log.info(
            "Change the '%s' model configurations according to pretrained branch '%s'.",
            model_branch,
            rule.get_model_branch(),
        )

    def _pretrained_keys(self) -> list[str]:
        if self.pretrained_is_multitask:
            return list(self.pretrained_model_params["model_dict"])
        task = self.pretrained_task
        return [self.default_branch] if task is None else [self.default_branch, task]

    def _pretrained_aliases(self) -> dict[str, str]:
        if self.pretrained_is_multitask:
            model_alias_dict, _ = get_model_dict(
                self.pretrained_model_params["model_dict"]
            )
            return dict(model_alias_dict)
        aliases = {self.default_branch: self.default_branch}
        task = self.pretrained_task
        if task is not None:
            aliases[task] = self.default_branch
        return aliases


def get_finetune_rule_single(
    single_param_target: dict[str, Any],
    model_param_pretrained: dict[str, Any],
    from_multitask: bool = False,
    model_branch: str = "Default",
    model_branch_from: str = "",
    change_model_params: bool = False,
) -> tuple[dict[str, Any], FinetuneRuleItem]:
    """Build one fine-tuning rule."""
    builder = FinetuneRuleBuilder(
        model_param_pretrained,
        single_param_target,
        change_model_params=change_model_params,
    )
    if from_multitask != builder.pretrained_is_multitask:
        raise ValueError("from_multitask does not match pretrained model params.")
    return builder.build_single_rule(
        single_param_target,
        model_branch=model_branch,
        model_branch_from=model_branch_from,
    )


def get_finetune_rules_from_model_params(
    pretrained_model_params: dict[str, Any],
    model_config: dict[str, Any],
    *,
    model_branch: str = "",
    change_model_params: bool = True,
    multitask_branch_error: str | None = None,
    missing_model_params_error: str | None = None,
) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
    """Build fine-tuning rules from already-loaded pretrained model params."""
    return FinetuneRuleBuilder(
        pretrained_model_params,
        model_config,
        model_branch=model_branch,
        change_model_params=change_model_params,
        multitask_branch_error=multitask_branch_error,
        missing_model_params_error=missing_model_params_error,
    ).build()
