# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer the selected pretrained weights into one fine-tuning task."""

from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import torch

from deepmd.checkpoint.definition import (
    checkpoint_descriptor,
    checkpoint_hybrid,
)
from deepmd.dpmodel.assembly.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.assembly.sharing import (
    SharedReference,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
    learned_atomic_models,
)
from deepmd.dpmodel.definition.records import (
    component_records,
    expand_model_composition,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    EnvironmentDescriptor,
    SelectableDescriptor,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.options.model.spin import (
    spin_selection,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.inheritance import (
    FinetuneRuleItem,
    match_learned_paths,
)
from deepmd.train.prepare.spin import (
    get_native_spin_finetune_state,
)
from deepmd.train.prepare.weights import (
    aligned_finetune_state,
    iter_finetune_weights,
    learned_parts,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)


@dataclass(frozen=True)
class TaskTransfer:
    """Inherited tensors in target order and readouts requiring calibration."""

    inherited: dict[str, torch.Tensor]
    retained_rows: dict[int, frozenset[int]]
    fitting: tuple[torch.nn.Module, ...]
    long_range: tuple[torch.nn.Module, ...]
    kernel_changed: bool


def _descriptor_path(source: TrainingSource, ref: SharedReference) -> str:
    """Locate a shared descriptor in the source task's module hierarchy."""
    task = source.task_params[ref.task]
    spin = spin_selection(task)
    prefix = "backbone_model." if spin is not None and spin.mode is None else ""
    for path, component, _ in component_records(task):
        if component is task.get("descriptor"):
            key = prefix + "atomic_model." + path
            if ref.index is not None:
                key += f"descrpt_list.{ref.index}."
            return key
    raise ValueError(f"Task {ref.task!r} has no standalone descriptor to share.")


def finetune_definition(
    source: TrainingSource,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> dict[str, Any]:
    """Bind inherited neighborhoods and input widths to the target composition."""
    prefix = f"model.{rule.source_task}.atomic_model."
    saved = source.task_params[rule.source_task]
    if "_fixed_charge_spin" in saved:
        params = {**params, "_fixed_charge_spin": saved["_fixed_charge_spin"]}
    script = expand_model_composition(saved)
    children = {
        index: part
        for index, part in enumerate(script.get("models", [script]))
        if "descriptor" in part
    }

    targets = {
        index: part
        for index, part in enumerate(params.get("models", [params]))
        if "descriptor" in part
    }
    paths = match_learned_paths(targets, children)

    def segment(config: dict, index: int | None, types: list[str]) -> dict:
        ref = rule.descriptor_source(index)
        path = _descriptor_path(source, ref)
        return checkpoint_descriptor(
            config,
            source.model_state,
            f"model.{ref.task}.{path}",
            (source.task_params[ref.task]["type_map"], types),
            source=ref.recorded_value(source.task_params),
        )

    def term(index: int, target: dict[str, Any]) -> dict[str, Any]:
        if "descriptor" not in target:
            return target
        index = paths[index]
        child = children[index]
        key = prefix
        if "models" in script or "use_srtab" in script:
            key += f"models.{index}."
        config = target["descriptor"]
        types = target.get("type_map", rule.type_map)
        if not rule.descriptor_sources:
            descriptor = checkpoint_descriptor(
                config,
                source.model_state,
                key + "descriptor.",
                (child.get("type_map", rule.source_types), types),
                source=child["descriptor"],
            )
        elif config["type"] == "hybrid":
            parts = [segment(item, i, types) for i, item in enumerate(config["list"])]
            descriptor = checkpoint_hybrid(config, parts, child["descriptor"])
        else:
            descriptor = segment(config, None, types)
        return {**target, "descriptor": descriptor}

    if "models" not in params:
        return term(0, params)
    models = [term(i, child) for i, child in enumerate(params["models"])]
    return {**params, "models": models}


def prepare_finetune_layout(
    source: TrainingSource,
    target: torch.nn.Module,
    rule: FinetuneRuleItem,
) -> None:
    """Bind the selected task's neighbor representation before sampling.

    Full weight transfer waits for the statistics of any new species.
    The neighborhood policy is independent of the type map.
    """
    policies = {
        name: layer
        for name, layer in target.named_modules()
        if isinstance(layer, SelectableDescriptor)
    }
    if not policies:
        return
    if rule.descriptor_sources:
        descriptor = target.get_descriptor()
        components = (
            enumerate(descriptor.descrpt_list)
            if isinstance(descriptor, DescrptHybrid)
            else [(None, descriptor)]
        )
        for index, component in components:
            ref = rule.descriptor_source(index)
            path = _descriptor_path(source, ref).removesuffix(".")
            ranked = SelectableDescriptor.ranked_paths(source.model_state, ref.task)
            if path in ranked:
                component.select_ranked_neighbors()
        return
    # A single descriptor can move across a composition boundary. Its
    # policy flags are relative to that descriptor, including hybrid leaves.
    single = len(learned_parts(target)) == 1

    def policy_path(name: str) -> str:
        return name.partition(".descriptor")[2] if single else name

    ranked = {
        policy_path(name)
        for name in SelectableDescriptor.ranked_paths(
            source.model_state, rule.source_task
        )
    }
    for name, layer in policies.items():
        if policy_path(name) in ranked:
            layer.select_ranked_neighbors()


def _retained_rows(
    pretrained: torch.nn.Module, target: torch.nn.Module
) -> dict[int, frozenset[int]]:
    """Index inherited rows before each learned term changes element order."""
    sources = learned_parts(pretrained)
    targets = learned_parts(target)
    rows = {}
    for path, original in match_learned_paths(targets, sources).items():
        old = set(sources[original].get_type_map())
        part = targets[path]
        elements = part.get_type_map()
        retained = frozenset(i for i, name in enumerate(elements) if name in old)
        if len(retained) == len(elements):
            continue
        for leaf in part.descriptor.iter_leaf_descriptors():
            if isinstance(leaf, EnvironmentDescriptor):
                for table in leaf.element_tables():
                    rows[id(table)] = retained
    return rows


def _prepare_transfer(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> tuple[torch.nn.Module, dict[int, frozenset[int]]]:
    """Materialize only the selected branch, independently for each type map."""
    pretrained, _ = source.restore_finetune_model(rule.source_task)
    pretrained = pretrained.to(default_device())
    rule.warn_config_mismatch(params, source.task_params)
    # Compositions project the parent statistics separately from each
    # learned term. A child may need rows outside the parent's type map.
    composed = any(
        isinstance(model.atomic_model, LinearEnergyAtomicModel)
        for model in (pretrained, target)
    )
    rows = {}
    if not rule.random_fitting and (rule.has_new_type or composed):
        rows = _retained_rows(pretrained, target)
    root = rule.descriptor_source(None)
    if root.index is not None:
        parts = learned_parts(pretrained)
        if len(parts) != 1:
            raise ValueError(
                f"Task {root.task!r} requires one learned component to select "
                f"hybrid descriptor {root.index}, got {list(parts)}."
            )
        part = next(iter(parts.values()))
        part.descriptor = part.descriptor.descrpt_list[root.index]
    if rule.indices is not None and not composed:
        pretrained.change_type_map(
            rule.type_map,
            model_with_new_type_stat=target if rule.has_new_type else None,
        )
    # The restored source is private to this transfer. Replace assigned
    # children only after projecting each into its own target order.
    for dest, ref in rule.descriptor_sources.items():
        if dest.index is None:
            continue
        owner, _ = source.restore_finetune_model(ref.task)
        component = owner.get_descriptor()
        if ref.index is not None:
            component = component.descrpt_list[ref.index]
        component = component.to(default_device())
        if owner.get_type_map() != rule.type_map:
            child = target.get_descriptor().descrpt_list[dest.index]
            component.change_type_map(rule.type_map, child)
        pretrained.get_descriptor().descrpt_list[dest.index] = component
    return pretrained, rows


def transfer_finetune_weights(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> TaskTransfer:
    """Copy compatible weights and identify the readouts that need calibration.

    A new task initializes its branch-local parameters. A frozen descriptor
    selected for feature extraction retains the complete task representation.
    An MoE fitting shares its network across tasks and retains the pretrained
    network. A conventional fitting starts from its own initialization.
    """
    pretrained, rows = _prepare_transfer(source, target, params, rule)
    learned = learned_parts(target)
    fresh_fitting = {
        path: part
        for path, part in learned.items()
        if rule.fresh_fitting(has_experts=part.fitting_net.has_experts())
    }
    local = set()
    if rule.random_fitting:
        local = {id(parameter) for parameter in branch_local_parameters(target)}
        if fresh_fitting and len(fresh_fitting) == len(learned):
            # The total energy may be calibrated on the composition itself.
            local.update(
                (id(target.atomic_model.out_bias), id(target.atomic_model.out_std))
            )
        if rule.preserve_descriptor_task:
            # A frozen extractor includes the chosen task's router and
            # increments. RANDOM alone starts from the shared weights.
            for part in learned_atomic_models(target.atomic_model):
                local.difference_update(
                    map(id, part.descriptor.branch_local_parameters())
                )

    if rule.convert_to_native_spin:
        weights = get_native_spin_finetune_state(
            target, pretrained, random_fitting=bool(fresh_fitting)
        )
        fresh_long_range = ()
        kernel_changed = False
    else:
        weights, fresh_long_range, kernel_changed = aligned_finetune_state(
            pretrained, target, fresh_fitting=set(fresh_fitting)
        )
    # Parameter identity protects every alias of a task-local increment.
    state = target.state_dict(keep_vars=True)
    # The fitting, its charge network and their statistics belong to the
    # same readout. Each analytical sibling retains its own element mapping.
    fresh_keys = tuple(
        path + suffix
        for path in fresh_fitting
        for suffix in ("fitting_net.", "long_range.", "out_bias", "out_std")
    )
    inherited = {}
    for key, value in iter_finetune_weights(state, target=target):
        if id(value) in local or key.startswith(fresh_keys) or key not in weights:
            continue
        weight = weights[key]
        if weight.shape != value.shape:
            raise ValueError(
                f"Shape mismatch for {key!r}. The checkpoint has {tuple(weight.shape)}, "
                f"but the target requires {tuple(value.shape)}."
            )
        # Keep references to the aligned destination slots through binding.
        # A spin conversion also returns unchanged target-only slots.
        if not rule.random_fitting and not weight.is_set_to(value):
            inherited[key] = value
        state[key] = weight
    target.load_state_dict(state)
    return TaskTransfer(
        inherited, rows, tuple(fresh_fitting.values()), fresh_long_range, kernel_changed
    )


@torch.no_grad()
def resolve_shared_transfers(
    models: Mapping[str, torch.nn.Module],
    rules: Mapping[str, FinetuneRuleItem],
    transfers: Mapping[str, TaskTransfer],
) -> None:
    """Resolve inherited values by bound tensor identity before calibration.

    A full descriptor can own a shared embedding whose only pretrained
    values come from a partial reference. Newly initialized element rows
    are not inherited, so each retained source supplies only its own rows.
    Task-local buffers have distinct identities and need no reconciliation.
    """
    claims: dict[
        torch.Tensor, list[tuple[str, torch.Tensor, frozenset[int] | None]]
    ] = {}
    for key in sorted(transfers):
        transfer = transfers[key]
        if not transfer.inherited:
            continue
        bound = models[key].state_dict(keep_vars=True)
        for path, value in transfer.inherited.items():
            name = f"task {rules[key].source_task!r} at {key}.{path}"
            claims.setdefault(bound[path], []).append(
                (name, value, transfer.retained_rows.get(id(value)))
            )

    updates = []

    def resolve(slot: torch.Tensor, values: list[tuple[str, torch.Tensor]]) -> None:
        if not values:
            return
        origin, first = values[0]
        for name, value in values[1:]:
            if not torch.equal(first, value):
                raise ValueError(
                    f"Conflicting values for shared state from {origin} and {name}. "
                    "Select a common source or use independent components."
                )
        if not any(slot.is_set_to(value) for _, value in values):
            updates.append((slot, first))

    for slot, candidates in claims.items():
        if all(value is slot for _, value, _ in candidates):
            continue
        if all(rows is None for _, _, rows in candidates):
            resolve(slot, [(name, value) for name, value, _ in candidates])
            continue
        for i in range(len(slot)):
            resolve(
                slot[i],
                [
                    (f"{name}[{i}]", value[i])
                    for name, value, rows in candidates
                    if rows is None or i in rows
                ],
            )

    for slot, value in updates:
        slot.copy_(value)
