# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve task-specific network settings and pretraining overrides."""

from __future__ import (
    annotations,
)

import logging
from collections.abc import (
    Iterator,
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

from deepmd.checkpoint.definition import (
    resolve_property_defaults,
)
from deepmd.checkpoint.tasks import (
    TaskDirectory,
)
from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
    RANDOM_HEAD,
    is_reserved_task,
    task_aliases,
)
from deepmd.dpmodel.assembly.build import (
    resolve_fitting_widths,
)
from deepmd.dpmodel.assembly.sharing import (
    SharedReference,
)
from deepmd.dpmodel.definition.constraints import (
    fitting_type_of,
    resolve_spin_protection,
    resolve_task_options,
    spin_protection_descriptors,
)
from deepmd.dpmodel.definition.names import (
    NEURON_ALIAS,
    canonical_descriptor_type,
)
from deepmd.dpmodel.definition.records import (
    component_records,
)
from deepmd.dpmodel.elements.type_map import (
    map_atom_exclude_types,
    map_pair_exclude_types,
    resolve_atom_ener,
    source_rows_for_target_types,
    transfer_rows_and_has_new_types,
)
from deepmd.dpmodel.nn.experts.configuration import (
    element_names,
)
from deepmd.dpmodel.options.descriptor.choices import (
    descrpt_variant_type_args,
)
from deepmd.dpmodel.options.model.fitting import (
    fitting_variant_type_args,
)
from deepmd.dpmodel.options.model.spin import (
    spin_selection,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.assembly.sharing import (
        SharedGroup,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

__all__ = [
    "FinetuneRuleItem",
    "apply_checkpoint_defaults",
    "get_finetune_rules",
    "inherit_task",
    "match_learned_paths",
    "project_network",
    "validate_fitting_layout",
    "validate_initialization",
    "validate_saved_readouts",
    "warn_configuration_mismatch_during_finetune",
    "warn_descriptor_config_differences",
]

log = logging.getLogger(__name__)

_IGNORED_DESCRIPTOR_KEYS = frozenset({"trainable", "moe"})
_MISSING = object()
_MAX_DESCRIPTOR_CONFIG_DIFFS = 20
_MAX_CONFIG_VALUE_LENGTH = 200


def apply_checkpoint_defaults(
    model_params: dict[str, Any],
    checkpoint_model_params: Mapping[str, Any],
    *,
    restart: bool = False,
) -> dict[str, Any]:
    """Resolve omitted input settings before applying fresh training defaults.

    Initialization and restart retain DeepSpin offsets. Only restart also
    inherits an explicitly recorded property statistics mode.
    """
    resolve_property_defaults(
        model_params, checkpoint_model_params, inherit_mode=restart
    )
    branches = model_params.get("model_dict", {DEFAULT_TASK_KEY: model_params})
    saved = checkpoint_model_params.get(
        "model_dict", {DEFAULT_TASK_KEY: checkpoint_model_params}
    )
    for key, branch in branches.items():
        _inherit_spin_protection(branch, saved, key)
    return model_params


def _inherit_spin_protection(
    target: Mapping[str, Any],
    sources: Mapping[str, dict[str, Any]],
    task: str,
    segments: Mapping[SharedReference, SharedReference] | None = None,
) -> None:
    """Match offsets to the same descriptor positions as the transferred weights."""
    leaves = dict(spin_protection_descriptors(target))
    if not leaves:
        return

    def recorded(name: str) -> dict[tuple[int, ...], dict[str, Any]]:
        # Resolving a hybrid moves its parent offset into the consuming leaves.
        return dict(spin_protection_descriptors(deepcopy(sources.get(name, {}))))

    saved = recorded(task)
    for dest, ref in (segments or {}).items():
        path = () if ref.index is None else (ref.index,)
        position = () if dest.index is None else (dest.index,)
        saved[position] = recorded(ref.task).get(path, {})
    for path, leaf in leaves.items():
        prior = saved.get(path, {})
        if "env_protection" not in prior:
            continue
        kind = canonical_descriptor_type(leaf["type"])
        if canonical_descriptor_type(prior["type"]) == kind:
            leaf.setdefault("env_protection", prior["env_protection"])


def _element_rows(params: dict[str, Any]) -> dict[str, list[str]]:
    """Identify the ordered labels of type and expert weights in one task."""
    rows = {}
    for path, node, types in component_records(params):
        if types is not None:
            rows[f"{path}type_map"] = types
        moe = node.get("moe")
        if moe is not None:
            elements = element_names(moe.get("element", True), types)
            if elements:
                rows[f"{path}moe.element"] = elements
    return rows


def validate_initialization(source: TrainingSource, layout: dict[str, Any]) -> None:
    """Match weight rows and preserve magnetic elements on restart."""
    branches = source.task_params
    models = layout.get("model_dict")
    if models is None:
        # A model-wide override applies to every inherited task.
        models = dict.fromkeys(branches, layout)
    for key, model in models.items():
        if key not in branches:
            raise ValueError(
                f"Cannot initialize task {key!r} from {source.path!r}. "
                f"Expected one of {list(branches)}."
            )
        branch = branches[key]
        current = _element_rows(model)
        # Missing metadata in a legacy checkpoint and fresh zero-valued
        # expert banks have no saved row assignments to compare.
        for name, saved in _element_rows(branch).items():
            if name not in current or current[name] == saved:
                continue
            raise ValueError(
                f"Cannot load '{source.path}' for task {key!r} with "
                f"{name} {current[name]}. The checkpoint requires "
                f"the ordered {name} {saved}."
            )
        if source.mode != "restart":
            continue
        # The model rebuilds spin gates from the input. Equal weight shapes
        # therefore cannot establish that the same elements carry spin.
        expected = spin_selection(branch)
        actual = spin_selection(model)
        if expected != actual:
            raise ValueError(
                f"Cannot restart '{source.path}' for task {key!r} with different "
                "spin settings (spin.use_spin, scheme or virtual_scale). "
                f"The checkpoint requires {expected}, got {actual}."
            )


def validate_fitting_layout(
    source: Mapping[str, Any], target: Mapping[str, Any], path: str
) -> None:
    """Match the observable, feature axes and hidden layers of a retained head."""
    for option in (
        "type",
        "property_name",
        "task_dim",
        "intensive",
        "neuron",
        "activation_function",
        "numb_fparam",
        "numb_aparam",
        "use_aparam_as_mask",
        "dim_case_embd",
    ):
        before = source.get(option)
        after = target.get(option)
        if option == "neuron" and (before == "auto" or after == "auto"):
            continue
        if before != after:
            raise ValueError(
                f"Cannot transfer {path}.{option} from {before!r} to {after!r}. "
                "Use --finetune with finetune_head='RANDOM' for a new readout."
            )


def validate_saved_readouts(source: TrainingSource, target: dict[str, Any]) -> None:
    """Check the effective head of each initialized or restarted task."""
    schema = Argument("fitting_net", dict, sub_variants=[fitting_variant_type_args()])

    def options(term: dict[str, Any]) -> dict[str, Any]:
        head = {**term.get("fitting_net", {}), "type": fitting_type_of(term)}
        return schema.normalize_value(head, trim_pattern="_*")

    for task, model in target.get("model_dict", {DEFAULT_TASK_KEY: target}).items():
        saved = source.task_params.get(task)
        if not saved:
            continue
        for path, current, previous in _matching_terms(model, saved):
            name = f"{task}.{path.removesuffix('descriptor')}fitting_net"
            validate_fitting_layout(options(previous), options(current), name)


def _inherited_heads(
    source: TrainingSource,
    targets: Mapping[str, dict[str, Any]],
    *,
    multitask: bool,
    source_task: str | None,
) -> dict[str, str]:
    """Resolve retained readouts by task identity, leaving new ones unassigned."""
    directory = TaskDirectory(source.model_params)
    branches = source.model_params.get("model_dict")
    # A single-task checkpoint stores its weights under Default even when
    # the training script names the task.
    names = (
        (DEFAULT_TASK_KEY, source.model_params.get("task"))
        if branches is None
        else branches
    )
    heads = {}
    for key, target in targets.items():
        resolve_task_options(target)
        if source_task is not None:
            target["finetune_head"] = source_task
        requested = target.get("finetune_head")
        if requested is not None and (
            not isinstance(requested, str) or not requested.strip()
        ):
            raise ValueError(
                f"Task {key!r} requires a nonempty finetune_head string, got {requested!r}."
            )
        if is_reserved_task(requested):
            aliases = names if branches is None else task_aliases(branches)
            if any(map(is_reserved_task, aliases)):
                raise ValueError(
                    "RANDOM is both a source task or alias and a request for a fresh "
                    "fitting. Select the intended source by its unambiguous task name."
                )
            if requested != RANDOM_HEAD:
                raise ValueError(
                    f"Use {RANDOM_HEAD!r} for a fresh fitting, got {requested!r}."
                )
            continue
        if requested is None:
            if multitask and key not in names:
                continue
            if not multitask and branches is not None:
                continue
            requested = key
        heads[key] = directory.resolve(requested) or DEFAULT_TASK_KEY
    return heads


def _shared_inheritance(
    groups: Mapping[str, SharedGroup] | None,
    heads: Mapping[str, str],
    descriptors: Mapping[str, str],
) -> dict[SharedReference, SharedReference]:
    """Identify a retained owner at each complete shared component position."""
    owners = {}
    for group in (groups or {}).values():
        sources = descriptors if group.links[0].field == "descriptor" else heads
        complete = [ref for ref in group.links if ref.level == 0]
        retained = [ref for ref in complete if ref.task in sources]
        if retained:
            owner = min(retained, key=lambda ref: (sources[ref.task], ref.task))
            for ref in complete:
                if ref.task not in sources:
                    owners[ref] = owner
    return owners


def get_finetune_rules(
    source: TrainingSource,
    model_config: dict[str, Any],
    source_task: str | None = None,
    change_model_params: bool = True,
    *,
    shared_links: Mapping[str, SharedGroup] | None = None,
    preserve_descriptor_task: bool = False,
    descriptor_tasks: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
    """Resolve source tasks and shared networks before projecting any definitions."""
    multitask = "model_dict" in model_config
    if multitask and source_task is not None:
        raise ValueError(
            "Multi-task fine-tuning requires a source per target. "
            "Omit --task and set finetune_head in each model_dict entry as needed."
        )

    # Each task owns its inherited defaults, even when input dictionaries
    # contain shared references to the same settings.
    requested = model_config.get("model_dict", {DEFAULT_TASK_KEY: model_config})
    targets = {key: deepcopy(task) for key, task in requested.items()}
    heads = _inherited_heads(
        source, targets, multitask=multitask, source_task=source_task
    )
    if not source.task_params:
        raise ValueError(f"No pretrained tasks found in {source.path!r}.")
    descriptors = heads.copy()
    if descriptor_tasks:
        directory = TaskDirectory(source.model_params)
        for key, name in descriptor_tasks.items():
            if key not in targets:
                raise ValueError(f"Unknown descriptor target task {key!r}.")
            selected = directory.resolve(name) or DEFAULT_TASK_KEY
            if key in heads and heads[key] != selected:
                raise ValueError(
                    f"Task {key!r} cannot inherit a descriptor from {selected!r} "
                    f"and a fitting from {heads[key]!r}."
                )
            descriptors[key] = selected
    owners = _shared_inheritance(shared_links, heads, descriptors)
    first = next(iter(source.task_params))
    rules = {}
    for key, target in targets.items():
        ref = SharedReference(key, "descriptor")
        owner = owners.get(ref, ref)
        head = descriptors.get(owner.task, first)
        rules[key] = inherit_task(
            target,
            source.task_params[head],
            task=key,
            head=head,
            random_fitting=key not in heads,
            resuming=multitask and key in heads and target.get("finetune_head") is None,
            change_model_params=change_model_params,
            preserve_descriptor_task=preserve_descriptor_task,
        )
    for ref, owner in owners.items():
        if ref.field == "descriptor":
            if ref.index is None and owner.index is None:
                continue
            # Only this segment follows the retained task. Unshared siblings
            # keep the task's own source, even if their dimensions coincide.
            origin = SharedReference(descriptors[owner.task], owner.field, owner.index)
            component = origin.recorded_value(source.task_params)
            target = ref.recorded_value(targets)
            if not isinstance(component, dict) or not isinstance(target, dict):
                raise ValueError(
                    f"Cannot share {ref!r} from {origin!r}: missing descriptor."
                )
            if not change_model_params and canonical_descriptor_type(
                component["type"]
            ) != canonical_descriptor_type(target["type"]):
                raise ValueError(
                    f"Cannot share {ref!r} of type {target['type']!r} from "
                    f"{origin!r} of type {component['type']!r}."
                )
            rules[ref.task].descriptor_sources[ref] = origin
        if change_model_params:
            ref.assign(targets, deepcopy(owner.recorded_value(targets)))
    for key, rule in rules.items():
        if change_model_params:
            rule.warn_overrides(requested[key], targets[key])
        else:
            _inherit_spin_protection(
                targets[key],
                source.task_params,
                rule.source_task,
                rule.descriptor_sources,
            )
    if not multitask:
        return targets[DEFAULT_TASK_KEY], rules
    shared = {k: deepcopy(v) for k, v in model_config.items() if k != "model_dict"}
    return {**shared, "model_dict": targets}, rules


def _format_config_value(value: Any) -> str:
    if value is _MISSING:
        return "(missing)"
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
) -> Iterator[tuple[str, Any, Any]]:
    if isinstance(input_config, Mapping) and isinstance(pretrained_config, Mapping):
        for key in sorted(input_config.keys() | pretrained_config.keys()):
            if key in ignored_keys:
                continue
            path = f"{prefix}.{key}" if prefix else str(key)
            if key == "exclude_types":
                target = _excluded_pairs(input_config.get(key))
                source = _excluded_pairs(pretrained_config.get(key), indices)
                if target != source:
                    yield path, target, source
            else:
                yield from _iter_descriptor_config_differences(
                    input_config.get(key, _MISSING),
                    pretrained_config.get(key, _MISSING),
                    path,
                    ignored_keys=ignored_keys,
                    indices=indices,
                )
        return
    if (
        isinstance(input_config, list)
        and isinstance(pretrained_config, list)
        and len(input_config) == len(pretrained_config)
        and all(isinstance(value, Mapping) for value in input_config)
        and all(isinstance(value, Mapping) for value in pretrained_config)
    ):
        for index, (target, source) in enumerate(
            zip(input_config, pretrained_config, strict=True)
        ):
            yield from _iter_descriptor_config_differences(
                target,
                source,
                f"{prefix}[{index}]",
                ignored_keys=ignored_keys,
                indices=indices,
            )
        return
    if input_config != pretrained_config:
        yield prefix, input_config, pretrained_config


def _descriptor_config_differences(
    input_descriptor: Mapping[str, Any],
    pretrained_descriptor: Mapping[str, Any],
    *,
    ignored_keys: frozenset[str],
    indices: list[int] | None = None,
    explicit_only: bool = False,
) -> list[tuple[str, Any, Any]]:
    """Return meaningful descriptor differences, ignoring implicit defaults."""
    if indices is None and input_descriptor == pretrained_descriptor:
        return []
    schema = Argument("descriptor", dict, sub_variants=[descrpt_variant_type_args()])
    try:
        target = schema.normalize_value(
            input_descriptor, do_default=not explicit_only, trim_pattern="_*"
        )
        source = schema.normalize_value(pretrained_descriptor, trim_pattern="_*")
    except ArgumentError:
        # A partial descriptor can be replaced by --use-pretrain-script.
        # Compare both raw definitions when either lacks a variant tag.
        target, source = input_descriptor, pretrained_descriptor
    return list(
        _iter_descriptor_config_differences(
            target,
            source,
            ignored_keys=ignored_keys,
            indices=indices,
        )
    )


def _format_descriptor_differences(
    differences: list[tuple[str, Any, Any]],
    *,
    overwrite: bool,
) -> str:
    lines = []
    shown = differences[:_MAX_DESCRIPTOR_CONFIG_DIFFS]
    for key, input_value, pretrained_value in shown:
        input_text = _format_config_value(input_value)
        pretrained_text = _format_config_value(pretrained_value)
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
    source_task: str = DEFAULT_TASK_KEY,
) -> None:
    """Warn when ``--use-pretrain-script`` overwrites descriptor config."""
    # Only a field supplied by the caller can be overwritten by a script.
    differences = [
        diff
        for diff in _descriptor_config_differences(
            input_descriptor,
            pretrained_descriptor,
            ignored_keys=_IGNORED_DESCRIPTOR_KEYS | {"exclude_types"},
            explicit_only=True,
        )
        if diff[1] is not _MISSING
    ]
    if not differences:
        return
    log.warning(
        "Pretrained branch %r will override the following descriptor settings.\n%s",
        source_task,
        _format_descriptor_differences(differences, overwrite=True),
    )


def warn_configuration_mismatch_during_finetune(
    input_descriptor: Mapping[str, Any],
    pretrained_descriptor: Mapping[str, Any],
    source_task: str = DEFAULT_TASK_KEY,
    *,
    indices: list[int] | None = None,
    inherited: bool = False,
    path: str = "descriptor",
) -> None:
    """Warn about descriptor changes that may affect pretrained weight reuse."""
    ignored_keys = _IGNORED_DESCRIPTOR_KEYS | {"seed"}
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
        "These descriptor settings differ from pretrained branch %r. "
        "Incompatible weights may be skipped, reinitialized or rejected.\n%s",
        source_task,
        _format_descriptor_differences(differences, overwrite=False),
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


def match_learned_paths[K](
    targets: Mapping[K, Any], sources: Mapping[K, Any]
) -> dict[K, K]:
    """Match a unique learned term across compositions, otherwise match by path."""
    if targets.keys() == sources.keys():
        return {path: path for path in targets}
    if len(sources) == len(targets) == 1:
        return {next(iter(targets)): next(iter(sources))}
    raise ValueError(
        "Fine-tuning requires matching learned sub-model paths or a single "
        f"learned part in each model, got {list(sources)} and {list(targets)}."
    )


def _matching_terms(
    target: Mapping[str, Any], pretrained: Mapping[str, Any]
) -> Iterator[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    """Match a single learned term across compositions or several by path."""
    sources = _learned_models(pretrained)
    targets = _learned_models(target)
    for path, original in match_learned_paths(targets, sources).items():
        yield path, targets[path], sources[original]


def _inherit_default_chg_spin(
    target: dict[str, Any], pretrained: Mapping[str, Any]
) -> None:
    """Inherit conditions at matching descriptor leaves without changing overrides."""
    if target.get("type") == "hybrid":
        for child, source in zip(
            target["list"], pretrained.get("list", ()), strict=False
        ):
            _inherit_default_chg_spin(child, source)
        return
    default = pretrained.get("default_chg_spin")
    if (
        default is not None
        and target.get("add_chg_spin_ebd")
        and target.get("default_chg_spin") is None
    ):
        target["default_chg_spin"] = list(default)


def _inherit_native_spin_fitting_widths(
    target: dict[str, Any], pretrained: Mapping[str, Any], rule: FinetuneRuleItem
) -> None:
    """Resolve automatic target widths against the pretrained fitting layout."""
    target_learned = _learned_model_config(target)
    source_learned = _learned_model_config(pretrained)
    if target_learned is None or source_learned is None:
        return
    if rule.fresh_fitting(
        has_experts=target_learned.get("fitting_net", {}).get("moe") is not None
    ):
        return
    target_widths = resolve_fitting_widths(dict(target_learned), resolve_auto=False)
    if target_widths is None or 0 not in target_widths:
        return
    source_widths = resolve_fitting_widths(
        {"type_map": pretrained["type_map"], **source_learned}
    )
    if source_widths is None:
        return
    if len(target_widths) != len(source_widths):
        raise ValueError(
            "Automatic native-spin fitting widths require matching layer counts: "
            f"pretrained={len(source_widths)}, target={len(target_widths)}."
        )
    fitting = target_learned["fitting_net"]
    fitting.pop(NEURON_ALIAS, None)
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
    source_task: str = DEFAULT_TASK_KEY
    random_fitting: bool = False
    resuming: bool = False
    convert_to_native_spin: bool = False
    inherit_descriptor: bool = False
    preserve_descriptor_task: bool = False
    descriptor_sources: dict[SharedReference, SharedReference] = field(
        default_factory=dict
    )
    indices: list[int] | None = field(init=False, default=None)
    has_new_type: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.source_types != self.type_map:
            self.indices, self.has_new_type = transfer_rows_and_has_new_types(
                self.source_types, self.type_map
            )

    def fresh_fitting(self, *, has_experts: bool) -> bool:
        """A new expert task inherits the shared readout with fresh task-local state."""
        return self.random_fitting and not has_experts

    def descriptor_source(self, index: int | None) -> SharedReference:
        """Locate the source of a complete descriptor or one hybrid child."""
        for dest, ref in self.descriptor_sources.items():
            if dest.index == index:
                return ref
        return SharedReference(self.source_task, "descriptor", index)

    def warn_overrides(
        self, requested: dict[str, Any], resolved: dict[str, Any]
    ) -> None:
        """Compare explicit overrides after shared components have their owners."""
        effective = _learned_models(resolved)
        for path, term in _learned_models(requested).items():
            supplied = term["descriptor"]
            selected = effective[path]["descriptor"]
            if "env_protection" in supplied and selected.get("type") == "hybrid":
                children = supplied.get("list", [{} for _ in selected["list"]])
                supplied = {"type": "hybrid", **supplied, "list": deepcopy(children)}
                for child, saved in zip(
                    supplied["list"], selected["list"], strict=False
                ):
                    child.setdefault("type", saved["type"])
                resolve_spin_protection(
                    {"spin": resolved.get("spin"), "descriptor": supplied}
                )
            if not self.descriptor_sources or "list" not in supplied:
                if supplied:
                    warn_descriptor_config_differences(
                        supplied, selected, self.source_task
                    )
                continue
            before, after = supplied["list"], selected["list"]
            if len(before) != len(after):
                log.warning(
                    "The pretrained script changes the number of hybrid descriptors "
                    "from %d to %d.",
                    len(before),
                    len(after),
                )
            for index, (child, saved) in enumerate(zip(before, after, strict=False)):
                ref = self.descriptor_source(index)
                warn_descriptor_config_differences(child, saved, ref.task)

    def warn_config_mismatch(
        self, target: Mapping[str, Any], sources: dict[str, dict[str, Any]]
    ) -> None:
        """Compare transferred descriptors with their actual source branches."""
        if self.descriptor_sources:
            descriptor = target["descriptor"]
            children = (
                enumerate(descriptor["list"])
                if descriptor["type"] == "hybrid"
                else [(None, descriptor)]
            )
            for index, child in children:
                ref = self.descriptor_source(index)
                warn_configuration_mismatch_during_finetune(
                    child,
                    ref.recorded_value(sources),
                    ref.task,
                    indices=self._descriptor_mapping(sources[ref.task], target),
                    inherited=self.inherit_descriptor,
                    path="descriptor" if index is None else f"descriptor.list[{index}]",
                )
            return
        for path, dest, source in _matching_terms(target, sources[self.source_task]):
            warn_configuration_mismatch_during_finetune(
                dest["descriptor"],
                source["descriptor"],
                self.source_task,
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
        return source_rows_for_target_types(old, new)


def _inherit_element_slots(
    source: dict[str, Any],
    target: dict[str, Any],
    source_types: list[str],
) -> None:
    """Keep the pretrained slot order when all source elements own increments."""
    bank = target.get("moe")
    if (
        source.get("moe") is None
        or bank is None
        or bank.get("element", True) is not True
    ):
        return
    elements = element_names(source["moe"].get("element", True), source_types)
    if elements:
        bank["element"] = elements


def project_network(
    region: str,
    network: dict[str, Any],
    overrides: dict[str, Any],
    source_types: list[str],
    target_types: list[str],
    indices: list[int] | None,
    *,
    use_pretrain_script: bool = False,
) -> dict[str, Any]:
    """Project an owned source network into target order and apply explicit fields.

    The training script inherits the source architecture and admits only
    task-specific overrides. Adaptation selects its own fitting options.
    Explicit values, including empty exclusions, use target indices. Each
    hybrid child has independent exclusions and expert slots.
    """
    if network.get("type") == "hybrid":
        children = overrides.get("list", ())
        for index, child in enumerate(network["list"]):
            project_network(
                region,
                child,
                children[index] if index < len(children) else {},
                source_types,
                target_types,
                indices,
                use_pretrain_script=use_pretrain_script,
            )
        return network

    if use_pretrain_script:
        overrides = _network_overrides(region, network, overrides)
    if indices is not None and "moe" not in overrides:
        _inherit_element_slots(network, network, source_types)
    if indices is not None and "exclude_types" not in overrides:
        excluded = network.get("exclude_types")
        if excluded and region == "descriptor":
            network["exclude_types"] = [
                list(pair) for pair in map_pair_exclude_types(excluded, indices)
            ]
        elif excluded:
            network["exclude_types"] = map_atom_exclude_types(excluded, indices)

    source_energies = network.get("atom_ener")
    network.update(overrides)
    if region == "fitting_net":
        if "atom_ener" in network:
            network["atom_ener"] = resolve_atom_ener(
                source_energies, overrides, target_types, indices
            )
        scale = network.get("scale")
        if "scale" not in overrides and indices is not None:
            if isinstance(scale, float):
                scale = [scale] * len(source_types)
            if isinstance(scale, list) and scale:
                network["scale"] = [
                    scale[i] if 0 <= i < len(scale) else 1.0 for i in indices
                ]
    return network


def _network_overrides(
    region: str, source: dict[str, Any], target: dict[str, Any]
) -> dict[str, Any]:
    """Select explicit fields accepted when inheriting the pretrained script."""
    overrides = {}
    if "trainable" in source or "trainable" in target:
        overrides["trainable"] = target.get("trainable", True)
    if source.get("moe") is None and target.get("moe") is not None:
        overrides["moe"] = target["moe"]
    if "exclude_types" in target:
        overrides["exclude_types"] = target["exclude_types"]
    if region == "descriptor":
        if target.get("default_chg_spin") is not None:
            overrides["default_chg_spin"] = target["default_chg_spin"]
        if "virtual_token_position" in target:
            overrides["virtual_token_position"] = target["virtual_token_position"]
    if region == "fitting_net" and "atom_ener" in target:
        overrides["atom_ener"] = target["atom_ener"]
    return overrides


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
    if not target.get("type_map"):
        raise ValueError(
            f"Fine-tuning target {task!r} requires a nonempty type_map or a model preset."
        )
    convert = _validate_native_spin_finetune(target, source)
    rule = FinetuneRuleItem(
        source_types=source["type_map"],
        type_map=target["type_map"],
        source_task=head,
        random_fitting=random_fitting,
        resuming=resuming and not convert,
        convert_to_native_spin=convert,
        inherit_descriptor=change_model_params,
        preserve_descriptor_task=preserve_descriptor_task,
    )
    if rule.has_new_type:
        missing = [
            name
            for name, index in zip(rule.type_map, rule.indices, strict=True)
            if index < 0
        ]
        log.warning(
            "Task %r includes atom types %s absent from the pretrained model.",
            task,
            missing,
        )
    if random_fitting:
        log.warning(
            "Task '%s' uses RANDOM fitting with the descriptor from branch '%s'. "
            "Training statistics determine the output bias.",
            task,
            head,
        )
    else:
        log.info("Task %r inherits weights from pretrained task %r.", task, head)
    if change_model_params:
        _inherit_model(target, source, rule)
    else:
        for _, dest, saved in _matching_terms(target, source):
            _inherit_default_chg_spin(dest["descriptor"], saved["descriptor"])
    if convert:
        _inherit_native_spin_fitting_widths(target, source, rule)
    return rule


def _inherit_model(
    target: dict[str, Any], source: dict[str, Any], rule: FinetuneRuleItem
) -> None:
    """Project the source networks into each learned term's own element order."""
    # A plain target may omit both networks when inheriting the script.
    if target.get("type") != "linear_ener":
        target.setdefault("descriptor", {})
    for _, dest, saved in _matching_terms(target, source):
        _inherit_networks(dest, saved, rule)


def _inherit_networks(
    target: dict[str, Any], source: Mapping[str, Any], rule: FinetuneRuleItem
) -> None:
    source_types = source.get("type_map", rule.source_types)
    target_types = target.get("type_map", rule.type_map)
    indices = (
        source_rows_for_target_types(source_types, target_types)
        if source_types != target_types
        else None
    )
    for region in ("descriptor", "fitting_net"):
        network = source.get(region)
        if network is None and (region == "descriptor" or not rule.random_fitting):
            raise ValueError(
                f"Cannot use --use-pretrain-script without {region!r} in the "
                "pretrained model definition."
            )
        overrides = target.get(region, {})
        if region == "fitting_net" and rule.random_fitting:
            # A fresh task can still share the pretrained element banks.
            if indices is not None and network is not None:
                _inherit_element_slots(network, overrides, source_types)
            target[region] = overrides
            continue
        target[region] = project_network(
            region,
            deepcopy(network),
            overrides,
            source_types,
            target_types,
            indices,
            use_pretrain_script=True,
        )
    if not rule.random_fitting and "long_range" in source:
        # The long-range module accompanies the fitting and takes the
        # trainability settings of the target task.
        long_range = deepcopy(source["long_range"])
        overrides = target.get("long_range", {})
        inherited = long_range.get("kernel", {}).get("type", "les")
        requested = overrides.get("kernel", {}).get("type", inherited)
        if requested != inherited:
            raise ValueError(
                f"Requested long_range.kernel.type={requested!r} conflicts with "
                f"{inherited!r} from pretrained task {rule.source_task!r}. "
                "Omit --use-pretrain-script to fine-tune with the target kernel."
            )
        for part in ("charge_net", "kernel"):
            long_range.setdefault(part, {})["trainable"] = overrides.get(part, {}).get(
                "trainable", True
            )
        target["long_range"] = long_range
