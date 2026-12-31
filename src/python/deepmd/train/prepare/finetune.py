# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer the selected pretrained weights into one fine-tuning task."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import torch

from deepmd.config.factory import (
    expand_model_composition,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
    learned_atomic_models,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.execution.bindings.factory import (
    checkpoint_descriptor,
)
from deepmd.execution.descriptors.base_descriptor import (
    GraphLowerState,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.train.prepare.inheritance import (
    FinetuneRuleItem,
)
from deepmd.train.prepare.spin import (
    get_native_spin_finetune_state,
)
from deepmd.train.prepare.weights import (
    aligned_finetune_state,
    learned_parts,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
    iter_finetune_weights,
)


@dataclass(frozen=True)
class FreshReadouts:
    """Readouts that need input calibration after one task's weight transfer."""

    fitting: tuple[torch.nn.Module, ...]
    long_range: tuple[torch.nn.Module, ...]


def finetune_definition(
    source: TrainingSource,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> dict[str, Any]:
    """Build input widths from the selected descriptor, leaving target tables intact."""
    prefix = f"model.{rule.model_branch}.atomic_model."
    script = expand_model_composition(source.task_params[rule.model_branch])
    children = {
        index: part
        for index, part in enumerate(script.get("models", [script]))
        if "descriptor" in part
    }

    def term(index: int, target: dict[str, Any]) -> dict[str, Any]:
        if "descriptor" not in target:
            return target
        if len(children) == 1:
            index = next(iter(children))
        if index not in children:
            raise ValueError(f"No learned source model at sub-model index {index}.")
        child = children[index]
        key = prefix
        if "models" in script or "use_srtab" in script:
            key += f"models.{index}."
        descriptor = checkpoint_descriptor(
            target["descriptor"],
            source.model_state,
            key + "descriptor.",
            (
                child.get("type_map", rule.source_types),
                target.get("type_map", rule.type_map),
            ),
        )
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
        if isinstance(layer, GraphLowerState)
    }
    if not policies:
        return
    # A single descriptor can move across a composition boundary. Its
    # policy flags are relative to that descriptor, including hybrid leaves.
    single = len(learned_parts(target)) == 1

    def policy_path(name: str) -> str:
        return name.partition(".descriptor")[2] if single else name

    disabled = {
        policy_path(name)
        for name in GraphLowerState.disabled_paths(
            source.model_state, rule.model_branch
        )
    }
    for name, layer in policies.items():
        if policy_path(name) in disabled:
            layer.disable_graph_lower()


def _pretrained_model(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> torch.nn.Module:
    """Materialize only the selected branch, independently for each type map."""
    pretrained, script = source.restore_finetune_model(rule.model_branch)
    pretrained = pretrained.to(env.DEVICE)
    rule.warn_config_mismatch(params, script)
    # A type change mutates the descriptor, statistics and fitting in place.
    # Each target starts with the original source order, including when it
    # restores a type that a different target drops.
    if rule.has_new_type:
        if learned_parts(target).keys() != learned_parts(pretrained).keys():
            raise ValueError(
                "Adding elements during fine-tuning requires matching learned "
                "sub-model paths."
            )
    # A composition transfers its learned terms and parent statistics
    # independently. Its source tables need not cover new target elements.
    if rule.indices is not None and not isinstance(
        pretrained.atomic_model, LinearEnergyAtomicModel
    ):
        pretrained.change_type_map(
            rule.type_map,
            model_with_new_type_stat=target if rule.has_new_type else None,
        )
    return pretrained


def transfer_finetune_weights(
    source: TrainingSource,
    target: torch.nn.Module,
    params: dict[str, Any],
    rule: FinetuneRuleItem,
) -> FreshReadouts:
    """Copy compatible weights and identify the readouts that need calibration.

    A new task initializes its branch-local parameters. A frozen descriptor
    selected for feature extraction retains the complete task representation.
    An MoE fitting shares its network across tasks and retains the pretrained
    network. A conventional fitting starts from its own initialization.
    """
    pretrained = _pretrained_model(source, target, params, rule)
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

    weights = (
        get_native_spin_finetune_state(
            target, pretrained, random_fitting=bool(fresh_fitting)
        )
        if rule.convert_to_native_spin
        else aligned_finetune_state(
            pretrained, target, fresh_fitting=set(fresh_fitting)
        )
    )
    # Parameter identity protects every alias of a task-local increment and
    # distinguishes missing learned weights from task-local grid buffers.
    state = target.state_dict(keep_vars=True)
    fresh_long_range: dict[str, torch.nn.Module] = {}
    # The fitting, its charge network and their statistics belong to the
    # same readout. Each analytical sibling retains its own element mapping.
    fresh_keys = tuple(
        path + suffix
        for path in fresh_fitting
        for suffix in ("fitting_net.", "long_range.", "out_bias", "out_std")
    )
    for key, value in iter_finetune_weights(state, target=target):
        if id(value) in local or key.startswith(fresh_keys) or key not in weights:
            if ".long_range." in key and isinstance(value, torch.nn.Parameter):
                owner = key.partition(".long_range.")[0]
                fresh_long_range[owner] = target.get_submodule(owner)
            continue
        weight = weights[key]
        if weight.shape != value.shape:
            raise ValueError(
                f"Shape mismatch for {key!r}. The checkpoint has {tuple(weight.shape)}, "
                f"but the target requires {tuple(value.shape)}."
            )
        state[key] = weight
    target.load_state_dict(state)
    return FreshReadouts(
        tuple(fresh_fitting.values()), tuple(fresh_long_range.values())
    )
