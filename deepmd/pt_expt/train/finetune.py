# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer the selected pretrained weights into one fine-tuning task."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
    check_slot_elements,
    fitting_has_experts,
)
from deepmd.dpmodel.train.finetune import (
    FinetuneRuleItem,
    get_finetune_rules_from_model_params,
    warn_configuration_mismatch_during_finetune,
)
from deepmd.pt_expt.checkpoint import (
    checkpoint_head_state,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    GraphLowerState,
)
from deepmd.pt_expt.model.checkpoint import (
    restore_model_state,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.train.checkpoint import (
    TrainingSource,
    iter_finetune_weights,
)
from deepmd.pt_expt.train.spin_finetune import (
    _learned_part_path,
    get_native_spin_finetune_state,
)


def get_finetune_rules(
    source: TrainingSource,
    model_config: dict[str, Any],
    model_branch: str = "",
    change_model_params: bool = True,
) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
    """Derive per-task rules from a checkpoint or frozen model already in memory."""
    return get_finetune_rules_from_model_params(
        source.model_params,
        model_config,
        model_branch=model_branch,
        change_model_params=change_model_params,
        multitask_branch_error=(
            "Multi-task fine-tuning does not support command-line branches chosen! "
            "Please define the 'finetune_head' in each model params!"
        ),
        missing_model_params_error=(
            "Cannot use --use-pretrain-script: the pretrained model does not "
            "contain full model params.  If finetuning from a .pte file, "
            "re-freeze it with the latest code so that model_def_script is embedded."
        ),
    )


def _aligned_weights(
    target: torch.nn.Module, state: dict[str, Any], prefix: str = ""
) -> dict[str, torch.Tensor]:
    """Align the selected learned component across plain and composed models."""
    weights = dict(iter_finetune_weights(state, prefix))
    target_root = _learned_part_path(target)
    if target_root is None:
        return weights
    roots = {
        key.partition(".descriptor.")[0] + "."
        for key in weights
        if key.startswith("atomic_model.") and ".descriptor." in key
    }
    if len(roots) != 1 or target_root in roots:
        return weights
    source_root = roots.pop()
    parts = tuple(
        source_root + name for name in ("descriptor.", "fitting_net.", "long_range.")
    )
    return {
        target_root + key.removeprefix(source_root)
        if key.startswith(parts)
        else key: value
        for key, value in weights.items()
    }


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
    if policies:
        weights = _aligned_weights(
            target, source.model_state, f"model.{rule.get_model_branch()}."
        )
        for name, layer in policies.items():
            if weights.get(f"{name}.graph_lower_disabled", False):
                layer.disable_graph_lower()


def _learned_parts(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """Identify the atomic models whose learned weights are transferred."""
    return {
        name: part
        for name, part in model.named_modules()
        if isinstance(part, DPAtomicModel)
    }


def _transfer_state(
    pretrained: torch.nn.Module, target: torch.nn.Module
) -> dict[str, torch.Tensor]:
    """Align each learned part independently of the parent output statistics."""
    sources = _learned_parts(pretrained)
    targets = _learned_parts(target)
    moved = sources.keys() != targets.keys()
    if moved and (len(sources) != 1 or len(targets) != 1):
        raise ValueError(
            "Fine-tuning requires matching learned sub-model paths or a single "
            f"learned part in each model, got {list(sources)} and {list(targets)}."
        )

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
            state[f"{name}.{key}"] = value
    return _aligned_weights(target, state)


def _pretrained_model(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> torch.nn.Module:
    """Materialize only the selected branch, independently for each type map."""
    head = rule.get_model_branch()
    if source.frozen_record is not None:
        from deepmd.pt_expt.export.archive import (
            deserialize_export_model,
        )

        pretrained = deserialize_export_model(source.frozen_record)
        script = source.model_params
    else:
        state = checkpoint_head_state(
            source.model_state,
            source.model_params,
            head if "model_dict" in source.model_params else None,
        )
        script = state["_extra_state"]["model_params"]
        pretrained = restore_model_state(state)
    pretrained = pretrained.to(env.DEVICE)
    if "descriptor" in params and "descriptor" in script:
        warn_configuration_mismatch_during_finetune(
            params["descriptor"], script["descriptor"], head
        )
    # A type change mutates the descriptor, statistics and fitting in place.
    # Each target starts with the original source order, including when it
    # restores a type that a different target drops.
    if rule.get_update_type():
        new_types = rule.get_has_new_type()
        if new_types:
            # The parent obtains new rows from the target at the same child
            # index and in the parent type order.
            parts = _learned_parts(target)
            if parts.keys() != _learned_parts(pretrained).keys() or any(
                part is not target.atomic_model
                and part.get_type_map() != target.get_type_map()
                for part in parts.values()
            ):
                raise ValueError(
                    "Adding elements during fine-tuning requires matching learned "
                    "sub-model paths and the parent's type_map on each target child."
                )
        pretrained.change_type_map(
            rule.get_finetune_tmap(),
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
    """Copy compatible weights and return owners of new long-range modules.

    For a new task the branch-local parameters start from their initialization.
    An MoE fitting shares its network across tasks and retains the pretrained
    network. A conventional fitting starts from its own initialization.
    """
    pretrained = _pretrained_model(source, target, params, rule)
    fresh_fitting = rule.get_random_fitting() and not fitting_has_experts(target)
    local = set()
    if rule.get_random_fitting():
        owned = {id(parameter) for parameter in branch_local_parameters(target)}
        local = {
            name
            for name, parameter in target.named_parameters()
            if id(parameter) in owned
        }
    state = target.state_dict()
    if rule.convert_to_native_spin:
        converted = get_native_spin_finetune_state(
            target, pretrained, random_fitting=fresh_fitting
        )
        state.update(
            {key: value for key, value in converted.items() if key not in local}
        )
        target.load_state_dict(state)
        return []

    # A plain and a bridged model locate the same learned part at different
    # paths. The target retains any analytical part absent from the source.
    weights = _transfer_state(pretrained, target)
    fresh_long_range: dict[str, torch.nn.Module] = {}
    for key, value in state.items():
        if (
            key in local
            or (fresh_fitting and ".descriptor." not in key)
            or key not in weights
        ):
            if ".long_range." in key:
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
