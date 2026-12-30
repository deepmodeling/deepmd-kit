# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer the selected pretrained weights into one fine-tuning task."""

from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import torch

from deepmd.config.branches import (
    resolve_checkpoint_head,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
    check_slot_elements,
    fitting_has_experts,
    learned_atomic_models,
)
from deepmd.execution.descriptors.base_descriptor import (
    GraphLowerState,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.train.prepare.inheritance import (
    FinetuneRuleItem,
    inherit_task,
    learned_parts,
)
from deepmd.train.prepare.spin import (
    get_native_spin_finetune_state,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
    iter_finetune_weights,
)
from deepmd.train.tasks import (
    DEFAULT_TASK_KEY,
)


def get_finetune_rules(
    source: TrainingSource,
    model_config: dict[str, Any],
    model_branch: str = "",
    change_model_params: bool = True,
    *,
    preserve_descriptor_task: bool = False,
) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
    """Derive per-task rules from a checkpoint or frozen model already in memory."""
    multitask = "model_dict" in model_config
    if multitask and model_branch:
        raise ValueError(
            "Multi-task fine-tuning does not support command-line branch "
            "selection. Define 'finetune_head' in each model branch."
        )

    # Each task owns its inherited defaults, even when input dictionaries
    # contain shared references to the same settings.
    targets = {
        key: deepcopy(task)
        for key, task in model_config.get(
            "model_dict", {DEFAULT_TASK_KEY: model_config}
        ).items()
    }
    branches = source.model_params.get("model_dict")
    # A named single task can be selected by its training name, but its
    # state dictionary still uses the single-task key.
    names = (
        (DEFAULT_TASK_KEY, source.model_params.get("task"))
        if branches is None
        else branches
    )
    rules = {}
    for key, target in targets.items():
        requested = model_branch or target.get("finetune_head")
        resume = multitask and requested is None and key in names
        if multitask and requested is None:
            requested = key if resume else "RANDOM"
        fresh = requested == "RANDOM" or (branches is not None and not requested)
        if branches is None:
            if requested and not fresh and requested not in names:
                raise ValueError(
                    "Single-task pretrained models only provide the "
                    f"{' or '.join(repr(n) for n in names if n)} branch, "
                    f"got {requested!r}."
                )
            head, params = DEFAULT_TASK_KEY, source.model_params
        else:
            # A random readout inherits the first available descriptor.
            head = resolve_checkpoint_head(branches, 0 if fresh else requested)
            params = branches[head]
        rules[key] = inherit_task(
            target,
            params,
            task=key,
            head=head,
            random_fitting=fresh,
            resuming=resume,
            change_model_params=change_model_params,
            preserve_descriptor_task=preserve_descriptor_task,
        )
    if not multitask:
        return targets[DEFAULT_TASK_KEY], rules
    shared = {k: deepcopy(v) for k, v in model_config.items() if k != "model_dict"}
    return {**shared, "model_dict": targets}, rules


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
        if isinstance(layer, GraphLowerState)
    }
    if not policies:
        return
    # A single descriptor can move across a composition boundary. Its
    # policy flags are relative to that descriptor, including hybrid leaves.
    prefix = f"model.{rule.model_branch}."
    single = len(learned_parts(target)) == 1

    def policy_path(name: str) -> str:
        return name.partition(".descriptor")[2] if single else name

    disabled = {
        policy_path(name.removeprefix(prefix).removesuffix(".graph_lower_disabled"))
        for name, value in source.model_state.items()
        if name.startswith(prefix) and name.endswith(".graph_lower_disabled") and value
    }
    for name, layer in policies.items():
        if policy_path(name) in disabled:
            layer.disable_graph_lower()


def _analytical_parts(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """List non-learned siblings in their relative composition order."""
    return [
        (f"atomic_model.models.{index}.", child)
        for index, child in enumerate(model.atomic_model.models)
        if not isinstance(child, DPAtomicModel)
    ]


def _transfer_state(
    pretrained: torch.nn.Module, target: torch.nn.Module
) -> dict[str, torch.Tensor]:
    """Align each learned part independently of the parent output statistics."""
    sources = learned_parts(pretrained)
    targets = learned_parts(target)
    moved = sources.keys() != targets.keys()
    if moved and (len(sources) != 1 or len(targets) != 1):
        raise ValueError(
            "Fine-tuning requires matching learned sub-model paths or a single "
            f"learned part in each model, got {list(sources)} and {list(targets)}."
        )

    # Parent statistics follow the external type map even if a learned child
    # uses a different order. A plain model owns both sets of tensors.
    state = pretrained.state_dict()
    for name, source in sources.items():
        child = next(iter(targets.values())) if moved else targets[name]
        old_types, new_types = source.get_type_map(), child.get_type_map()
        if old_types == new_types:
            continue
        if sorted(old_types) != sorted(new_types):
            raise ValueError(
                "Fine-tuning requires the same elements in corresponding learned "
                f"sub-models after parent type_map alignment, got {old_types} "
                f"and {new_types}."
            )
        source.change_type_map(new_types)
        for key, value in source.state_dict().items():
            # A plain source supplies both the parent statistics and the
            # child's network. Only the network takes the child's order.
            if source is pretrained.atomic_model and key in {"out_bias", "out_std"}:
                continue
            state[name + key] = value
    if not moved:
        return state

    (old,) = sources
    (new,) = targets
    if sources[old] is pretrained.atomic_model or targets[new] is target.atomic_model:
        # Across a composition boundary only the network changes location.
        parts = tuple(
            old + part for part in ("descriptor.", "fitting_net.", "long_range.")
        )
        return {
            new + key.removeprefix(old) if key.startswith(parts) else key: value
            for key, value in state.items()
        }

    # A learned child that moves within a composition takes its statistics
    # with it. Matching by index would assign its bias to an analytical term.
    aligned = {
        key: value
        for key, value in state.items()
        if not key.startswith("atomic_model.models.")
    }
    sources[old].state_dict(destination=aligned, prefix=new)
    for (_, source_part), (prefix, target_part) in zip(
        _analytical_parts(pretrained), _analytical_parts(target), strict=False
    ):
        if (
            type(source_part) is type(target_part)
            and source_part.get_type_map() == target_part.get_type_map()
        ):
            source_part.state_dict(destination=aligned, prefix=prefix)
    return aligned


def _pretrained_model(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> torch.nn.Module:
    """Materialize only the selected branch, independently for each type map."""
    pretrained, script = source.finetune_head(rule.model_branch)
    pretrained = pretrained.to(env.DEVICE)
    rule.warn_config_mismatch(params, script)
    # A type change mutates the descriptor, statistics and fitting in place.
    # Each target starts with the original source order, including when it
    # restores a type that a different target drops.
    if rule.indices is not None:
        new_types = rule.has_new_type
        if new_types:
            # The parent obtains new rows from the target at the same child
            # index and in the parent type order.
            parts = learned_parts(target)
            if parts.keys() != learned_parts(pretrained).keys() or any(
                part is not target.atomic_model
                and part.get_type_map() != target.get_type_map()
                for part in parts.values()
            ):
                raise ValueError(
                    "Adding elements during fine-tuning requires matching learned "
                    "sub-model paths and the parent's type_map on each target child."
                )
        pretrained.change_type_map(
            rule.type_map,
            model_with_new_type_stat=target if new_types else None,
        )
    check_slot_elements(target, pretrained)
    return pretrained


def transfer_finetune_weights(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> list[torch.nn.Module]:
    """Copy compatible weights and return owners of new long-range networks.

    A new task initializes its branch-local parameters. A frozen descriptor
    selected for feature extraction retains the complete task representation.
    An MoE fitting shares its network across tasks and retains the pretrained
    network. A conventional fitting starts from its own initialization.
    """
    pretrained = _pretrained_model(source, target, params, rule)
    fresh_fitting = rule.random_fitting and not fitting_has_experts(target)
    local = set()
    if rule.random_fitting:
        local = {id(parameter) for parameter in branch_local_parameters(target)}
        if rule.preserve_descriptor_task:
            # A frozen extractor includes the chosen task's router and
            # increments. RANDOM alone starts from the shared weights.
            for part in learned_atomic_models(target.atomic_model):
                local.difference_update(
                    map(id, part.descriptor.branch_local_parameters())
                )

    weights = (
        get_native_spin_finetune_state(target, pretrained, random_fitting=fresh_fitting)
        if rule.convert_to_native_spin
        else _transfer_state(pretrained, target)
    )
    # Parameter identity protects every alias of a task-local increment and
    # distinguishes missing learned weights from task-local grid buffers.
    state = target.state_dict(keep_vars=True)
    fresh_long_range: dict[str, torch.nn.Module] = {}
    for key, value in iter_finetune_weights(state):
        if (
            id(value) in local
            or (fresh_fitting and ".descriptor." not in key)
            or key not in weights
        ):
            if ".long_range." in key and isinstance(value, torch.nn.Parameter):
                owner = key.partition(".long_range.")[0]
                fresh_long_range[owner] = target.get_submodule(owner)
            continue
        weight = weights[key]
        if weight.shape != value.shape:
            raise ValueError(
                f"the pretrained parameter {key!r} has shape {tuple(weight.shape)}, "
                f"but {key!r} has shape {tuple(value.shape)}; MoE adds weights to "
                "a model, so its expert count and its elements have to match the "
                "pretrained model"
            )
        state[key] = weight
    target.load_state_dict(state)
    return list(fresh_long_range.values())
