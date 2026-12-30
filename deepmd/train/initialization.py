# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration, weight transfer and sharing before optimizer construction."""

from __future__ import (
    annotations,
)

import logging
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch
import torch.distributed as dist

from deepmd.config.multi_task import (
    shared_finetune_groups,
)
from deepmd.data.stat_file import (
    open_stat_file,
    stat_file_specs_by_task,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
    expert_atomic_models,
    fitting_has_experts,
    learned_atomic_models,
)
from deepmd.execution.runtime.precision import (
    precision_scope,
)
from deepmd.train.bias import (
    change_model_out_bias,
)
from deepmd.train.data import (
    DEFAULT_TASK_KEY,
    TrainingTask,
    TrainingTaskConfig,
    bind_task_data,
)
from deepmd.train.distributed import (
    broadcast_model_stat,
)
from deepmd.train.finetune import (
    prepare_finetune_layout,
    transfer_finetune_weights,
)
from deepmd.train.gradient import (
    separate_gradient_storage,
)
from deepmd.train.inheritance import (
    FinetuneRuleItem,
    finetune_sharing,
)
from deepmd.train.spin_finetune import (
    compute_native_spin_input_stats,
    resolve_spin_calibration,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from deepmd.train.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.wrapper import (
        ModelWrapper,
    )

log = logging.getLogger(__name__)


def initialize_statistics(
    wrapper: ModelWrapper,
    configs: Mapping[str, TrainingTaskConfig],
    source: TrainingSource | None,
    rules: Mapping[str, FinetuneRuleItem] | None,
    *,
    amp: bool,
    run_on_chief: Callable[..., None],
    broadcast: Callable[[Any], Any],
) -> bool:
    """Restore the model layout before sampling and return whether buffers changed."""
    specs = stat_file_specs_by_task(
        {key: config.stat_file_spec for key, config in configs.items()},
        list(configs),
    )
    observed: dict[str, list[str] | None] = {}
    if source is not None:
        log.info("Loading %s weights from %s.", source.mode, source.path)
        if source.mode == "finetune":
            assert rules is not None
            for key, task in wrapper.tasks.items():
                prepare_finetune_layout(source, task.model, rules[key])
        else:
            source.validate_tasks({key: c.model_params for key, c in configs.items()})
            source.restore_weights(wrapper)
        if source.mode == "restart":
            branches = source.model_params.get(
                "model_dict", {DEFAULT_TASK_KEY: source.model_params}
            )
            observed = {
                key: params.get("info", {}).get("observed_type")
                for key, params in branches.items()
            }

    for key, task in wrapper.tasks.items():
        bind_task_data(task, configs[key])

    def calibrate(task: TrainingTask) -> None:
        # Statistics precede the step schedule. An explicit policy prevents
        # descriptor autocast settings from affecting the calibration.
        key = task.key
        info = configs[key].model_params.get("info", {})
        with (
            precision_scope(torch.float32 if amp else None),
            open_stat_file(specs[key]) as path,
        ):
            task.model.compute_or_load_stat(
                sampled_func=task.sample,
                stat_file_path=path,
                preset_observed_type=info.get("observed_type"),
            )
            observed[key] = task.model.atomic_model.observed_type

    changed = False
    for key, task in wrapper.tasks.items():
        if source is None or (rules is not None and rules[key].get_has_new_type()):
            changed = True
            run_on_chief(
                partial(calibrate, task),
                operation=f"statistics initialization for task {key!r}",
            )
    wrapper.record_observed_types(broadcast(observed) if changed else observed)
    return changed


def _share_statistics(
    wrapper: ModelWrapper,
    configs: Mapping[str, TrainingTaskConfig],
    shared_links: dict[str, Any] | None,
    rules: Mapping[str, FinetuneRuleItem] | None,
    *,
    changed: bool,
    distributed: bool,
    run_on_chief: Callable[..., None],
) -> dict[str, Any]:
    options = {}
    if shared_links is not None:
        protection = [
            config.model_params.get("data_stat_protect", 1e-2)
            for config in configs.values()
        ]
        if not np.allclose(protection, protection[0]):
            raise ValueError(
                "Model key 'data_stat_protect' must be the same in each branch when multitask!"
            )
        options = {
            "model_key_prob_map": {
                key: task.probability for key, task in wrapper.tasks.items()
            },
            "data_stat_protect": protection[0],
        }
        if changed:
            # Only groups adding species need merged rows before transfer.
            # Sharing other weights here would alias independent checkpoint
            # writes before the pretrained owner has been selected.
            links = shared_links
            if rules is not None:
                links = {
                    name: group
                    for name, group in shared_links.items()
                    if group["links"][0]["shared_type"].startswith("descriptor")
                    and any(
                        rules[link["model_key"]].get_has_new_type()
                        for link in group["links"]
                    )
                }
            run_on_chief(
                partial(wrapper.share_params, links, resume=False, **options),
                operation="shared statistics merge",
            )
    if distributed and changed:
        for task in wrapper.tasks.values():
            broadcast_model_stat(task.model)
    return options


def bind_parameters(
    wrapper: ModelWrapper,
    configs: Mapping[str, TrainingTaskConfig],
    source: TrainingSource | None,
    rules: dict[str, FinetuneRuleItem] | None,
    shared_links: dict[str, Any] | None,
    *,
    changed: bool,
    distributed: bool,
    run_on_chief: Callable[..., None],
) -> dict[str, Any] | None:
    """Bind shared tensors after calibration and before optimizer role selection."""
    options = _share_statistics(
        wrapper,
        configs,
        shared_links,
        rules,
        changed=changed,
        distributed=distributed,
        run_on_chief=run_on_chief,
    )
    spin_calibration: set[str] = set()
    if source is not None and source.mode == "finetune":
        assert rules is not None
        # Inherited rows replace the corresponding statistics. New species
        # retain their statistics from the target training data.
        fresh_long_range = {}
        for key, task in wrapper.tasks.items():
            owners = transfer_finetune_weights(
                source, task.model, configs[key].model_params, rules[key]
            )
            if owners:
                fresh_long_range[key] = owners
        shared_links = finetune_sharing(
            wrapper.model, rules, shared_links, fresh_long_range=fresh_long_range
        )
        spin_calibration = resolve_spin_calibration(wrapper.model, rules, shared_links)
        run_on_chief(
            partial(
                _initialize_finetune_readouts,
                wrapper,
                rules,
                shared_links or {},
                options,
                fresh_long_range,
            ),
            operation="fine-tuning readout statistics",
        )
        if distributed:
            for owners in fresh_long_range.values():
                for owner in owners:
                    broadcast_model_stat(owner.long_range)

    if shared_links is not None:
        wrapper.share_params(shared_links, resume=True, **options)
    # Sharing can replace the descriptor. Check the modules that actually
    # participate in the task's derivative graph.
    for task in wrapper.tasks.values():
        if isinstance(task.loss, EnergyLoss) and task.loss.has_h:
            _validate_hessian_model(task.model, task.loss)

    if rules is not None:
        _calibrate_finetune(
            wrapper,
            rules,
            spin_calibration,
            distributed=distributed,
            run_on_chief=run_on_chief,
        )

    # The single-model MoE increment repeats the shared weight's gradient.
    if not wrapper.multi_task:
        for parameter in branch_local_parameters(wrapper.model[DEFAULT_TASK_KEY]):
            parameter.requires_grad_(False)
    # A shared weight and its task increment receive slices of the same
    # backward buffer, but the optimizer updates the two gradients separately.
    separate_gradient_storage(
        parameter
        for task in wrapper.tasks.values()
        for parameter in branch_local_parameters(task.model)
    )
    _freeze_descriptors(wrapper, source)
    return shared_links


def _calibrate_finetune(
    wrapper: ModelWrapper,
    rules: Mapping[str, FinetuneRuleItem],
    spin_calibration: set[str],
    *,
    distributed: bool,
    run_on_chief: Callable[..., None],
) -> None:
    """Fit readout biases after the shared grid and magnetic statistics are final."""
    for key, task in wrapper.tasks.items():
        for part in learned_atomic_models(task.model.atomic_model):
            readout = part.long_range
            if readout is None or not readout.needs_grid_stats():
                continue
            run_on_chief(
                partial(readout.size_k_grid, task.sample),
                operation=f"reciprocal grid initialization for task {key!r}",
            )
            if distributed:
                dist.broadcast(readout.k_grid_bounds, src=0)

    spin_tasks = [
        (task.model, task.sample, task.probability)
        for key, task in wrapper.tasks.items()
        if key in spin_calibration
    ]
    if spin_tasks:
        run_on_chief(
            partial(compute_native_spin_input_stats, spin_tasks),
            operation="native-spin input statistics",
        )

    for key, rule in rules.items():
        if rule.get_resuming():
            continue
        task = wrapper.tasks[key]
        run_on_chief(
            partial(
                change_model_out_bias,
                task.model,
                task.sample,
                bias_adjust_mode=(
                    "set-by-statistic"
                    if rule.get_random_fitting()
                    else "change-by-statistic"
                ),
                recompute_input_stats=False,
            ),
            operation=f"fine-tuning statistics for task {key!r}",
        )
        if distributed:
            broadcast_model_stat(task.model)


def _validate_hessian_model(model: torch.nn.Module, loss: EnergyLoss) -> None:
    """Check differentiability and consistency of the supervised energy."""
    if not model.do_grad_r("energy"):
        raise ValueError("Hessian supervision requires differentiable energy")
    if loss.hvp is None:
        return
    if model.has_spin():
        raise ValueError("loss.hvp requires a differentiable nonmagnetic energy graph")
    if model.atomic_model.atom_exclude_types:
        raise ValueError("loss.hvp requires all atoms to participate in the energy")
    if loss.hvp.method != "finite_difference":
        return
    # Both displaced forces must come from the same energy function.
    dropout = {
        name
        for module in model.modules()
        for name in getattr(module, "active_dropout_options", ())
    }
    if dropout:
        raise ValueError(
            "Finite differences require deterministic forces. "
            f"Set {', '.join(sorted(dropout))} to 0."
        )
    for learned in expert_atomic_models(model):
        for component in (learned.descriptor, learned.fitting_net):
            moe = component.expert_options().get("moe")
            if moe and moe["element"] and moe["mat_prob"]:
                raise ValueError(
                    "Finite differences require deterministic expert routing. "
                    "Set moe.mat_prob to 0."
                )


def _freeze_descriptors(wrapper: ModelWrapper, source: TrainingSource | None) -> None:
    """Freeze entire descriptor trees after resolving shared parameter identities."""
    descriptors = [
        module
        for module in wrapper.modules()
        if isinstance(module, BaseDescriptor)
        and getattr(module, "trainable", True) is False
    ]
    # Contact histories are branch-local buffers, independent of optimizer
    # flags. Restarts without a recorded freeze policy keep observing batches.
    for descriptor in descriptors:
        clamp = getattr(descriptor, "contact_clamp", None)
        if clamp is not None:
            clamp.frozen = wrapper.train_infos.setdefault(
                "freeze_descriptor_contacts", source is None or source.mode != "restart"
            )
    parameters = {
        parameter
        for descriptor in descriptors
        for parameter in descriptor.parameters()
        if parameter.requires_grad
    }
    if not parameters:
        return
    if source is not None and source.keep_descriptor_trainability(wrapper):
        log.warning(
            "Restarting %s with %d trainable parameters in descriptors marked "
            "trainable=False to preserve optimizer updates. Use --init-model "
            "to freeze these parameters and start a fresh optimizer.",
            source.path,
            len(parameters),
        )
        return
    for parameter in parameters:
        parameter.requires_grad_(False)


def _initialize_finetune_readouts(
    wrapper: ModelWrapper,
    rules: dict[str, FinetuneRuleItem],
    groups: dict[str, Any],
    share_kwargs: dict[str, Any],
    fresh_long_range: dict[str, list[torch.nn.Module]],
) -> None:
    """Calibrate new readouts before binding shared parameters and statistics.

    Shared networks retain inherited input statistics or pool the training
    samples of all tasks in a new group according to their probabilities.
    """
    fresh = {
        key
        for key, rule in rules.items()
        if rule.get_random_fitting()
        and not fitting_has_experts(wrapper.tasks[key].model)
    }
    fresh_charge = set(fresh_long_range)
    merge = {}
    for name, inherited, tasks in shared_finetune_groups(
        rules, groups, fresh_long_range=fresh_long_range
    ):
        group = groups[name]
        component = group["links"][0]["shared_type"]
        pending = fresh_charge if component == "long_range" else fresh
        if inherited:
            pending.difference_update(tasks)
        elif tasks[0] in pending:
            merge[name] = group

    # Initialization for new elements already collects the fitting moments.
    for key, task in wrapper.tasks.items():
        if key not in fresh or rules[key].get_has_new_type():
            continue
        for part in learned_atomic_models(task.model.atomic_model):
            part.fitting_net.compute_input_stats(
                task.sample, protection=part.data_stat_protect
            )
    for key, owners in fresh_long_range.items():
        for owner in owners:
            owner.long_range.copy_case_embd(owner.fitting_net.case_embd)
            if key in fresh_charge and not rules[key].get_has_new_type():
                owner.compute_long_range_network_stat(wrapper.tasks[key].sample)
    if merge:
        wrapper.share_params(merge, resume=False, **share_kwargs)
