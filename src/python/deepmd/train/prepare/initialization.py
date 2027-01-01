# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration, weight transfer and sharing before optimizer construction."""

from __future__ import (
    annotations,
)

import logging
from dataclasses import (
    dataclass,
    replace,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
    expert_atomic_models,
)
from deepmd.dpmodel.stats.bias import (
    collect_observed_types,
)
from deepmd.dpmodel.stats.cache import (
    open_stat_file,
    stat_file_specs_by_task,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.execution.bindings.state import (
    eligible_owners,
)
from deepmd.execution.neighbor.statistics import (
    UpdateSel,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.precision import (
    precision_scope,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)
from deepmd.train.input import (
    TrainingTaskConfig,
    bind_tasks,
)
from deepmd.train.loss import (
    EnergyLoss,
    build_loss,
)
from deepmd.train.prepare.bias import (
    change_model_out_bias,
)
from deepmd.train.prepare.finetune import (
    TaskTransfer,
    finetune_definition,
    prepare_finetune_layout,
    resolve_shared_transfers,
    transfer_finetune_weights,
)
from deepmd.train.prepare.spin import (
    compute_native_spin_input_stats,
)
from deepmd.train.tasks import (
    TrainingTask,
    bind_task_data,
)
from deepmd.train.update.distributed import (
    broadcast_model_stat,
)
from deepmd.train.update.gradient import (
    register_gradient_clone_hooks,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
        Sequence,
    )

    from deepmd.config.multi_task import (
        SharedGroup,
        SharedReference,
    )
    from deepmd.data.sources import (
        NeighborStatData,
    )
    from deepmd.train.objective import (
        TrainingObjective,
    )
    from deepmd.train.prepare.inheritance import (
        FinetuneRuleItem,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.tasks import (
        TrainingBindings,
    )

log = logging.getLogger(__name__)


def _neighbor_data(task: TrainingTaskConfig) -> NeighborStatData:
    log.info("Calculating neighbor statistics for task %r.", task.key)
    return task.training_data.neighbor_data(task.model_params.get("type_map"))


def prepare_task_configs(
    config: dict[str, Any],
    *,
    compute_neighbor_stats: bool,
    recorded: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, TrainingTaskConfig]:
    """Resolve each task once, keeping measured selections in the run script."""
    if "model_dict" in config["model"]:
        modules = torch.nn.ModuleDict()
        for name in config["model"]["model_dict"]:
            if hasattr(modules, name):
                raise ValueError(
                    f"model.model_dict.{name} conflicts with a PyTorch module attribute."
                )
    tasks = {}
    for task in bind_tasks(config):
        if not task.model_params.get("type_map"):
            raise ValueError(
                f"Training task {task.key!r} requires a nonempty model.type_map."
            )
        selector = UpdateSel(
            partial(_neighbor_data, task) if compute_neighbor_stats else None,
            task.model_params["type_map"],
            recorded=recorded.get(task.key) if recorded is not None else None,
        )
        model = BaseModel.resolve_selection(dict(task.model_params), selector)
        minimum = selector.min_nbor_dist
        if minimum is not None or recorded is not None:
            task = replace(task, model_params=model, min_nbor_dist=minimum)
            if "model_dict" in config["model"]:
                config["model"]["model_dict"][task.key] = model
            else:
                config["model"] = model
        tasks[task.key] = task
    return tasks


def build_tasks(
    config: dict[str, Any],
    configs: Mapping[str, TrainingTaskConfig],
    bindings: TrainingBindings,
    *,
    readers: Mapping[str, tuple[Any, Any | None]],
) -> dict[str, TrainingTask]:
    """Bind open readers, models and losses in task order."""
    source = bindings.source
    reference = bindings.reference_state
    tasks = {}
    for key, params in configs.items():
        definition = params.model_params
        if bindings.finetune_links is not None:
            assert source is not None
            definition = finetune_definition(
                source, definition, bindings.finetune_links[key]
            )
        model = get_model(
            definition,
            reference_state=reference,
            prefix=f"model.{key}.",
        ).to(env.DEVICE)
        loss = build_loss(
            params.loss_params,
            model,
            start_lr=config["learning_rate"]["start_lr"],
        )
        tasks[key] = TrainingTask(
            key,
            model,
            loss,
            *readers[key],
            valid_numb_batch=params.valid_numb_batch,
        )
    if source is None and "model_dict" in config["model"]:
        _assign_case_codes(
            {key: task.model for key, task in tasks.items()}, list(tasks)
        )
    return tasks


def configure_neighbor_graph_method(
    tasks: Mapping[str, TrainingTask], requested: str
) -> None:
    """Select the search backend independently of how frames are packed."""
    from deepmd.execution.neighbor.graph_builder import (
        resolve_neighbor_graph_method,
    )

    # NVALCHEMI supplies full neighborhoods. A bounded search can use a
    # cell list unless an all-pairs search is explicitly requested.
    bounded_method = "dense" if requested == "dense" else "auto"
    full = []
    for task in tasks.values():
        target = task.model
        if model_uses_bounded_neighbors(target):
            target.neighbor_graph_method = bounded_method
        else:
            full.append(target)
    if full:
        resolved = resolve_neighbor_graph_method(requested, env.DEVICE)
        for target in full:
            target.neighbor_graph_method = resolved
    elif requested not in ("auto", "dense"):
        raise ValueError(
            f"training.neighbor_graph_method={requested!r} requires a "
            "full-neighborhood model. Use 'auto' or 'dense' for bounded neighbors."
        )


def _saved_observed_type(params: Mapping[str, Any] | None) -> list[str] | None:
    """Read recorded element coverage from a task definition when present."""
    if not params:
        return None
    return (params.get("info") or {}).get("observed_type")


def bind_task_layout(
    wrapper: TrainingObjective,
    configs: Mapping[str, TrainingTaskConfig],
    source: TrainingSource | None,
    rules: Mapping[str, FinetuneRuleItem] | None,
    shared_links: Mapping[str, SharedGroup] | None,
) -> dict[str, list[str] | None]:
    """Bind readers to the effective model layout and retain known element coverage."""
    observed: dict[str, list[str] | None] = {}
    if source is not None:
        log.info("Loading %s weights from %s.", source.mode, source.path)
        if source.mode == "finetune":
            assert rules is not None
            for key, task in wrapper.tasks.items():
                rule = rules[key]
                prepare_finetune_layout(source, task.model, rule)
                if rule.resuming and not rule.has_new_type:
                    observed[key] = _saved_observed_type(
                        source.task_params.get(rule.model_branch)
                    )
        else:
            source.validate_tasks({key: c.model_params for key, c in configs.items()})
            source.restore_weights(wrapper)
            observed = {
                key: _saved_observed_type(params)
                for key, params in source.task_params.items()
            }

    if shared_links:
        wrapper.prepare_shared_parameters(shared_links, calibrate=source is None)
    for key, task in wrapper.tasks.items():
        bind_task_data(task, configs[key])
    return observed


def initialize_statistics(
    wrapper: TrainingObjective,
    configs: Mapping[str, TrainingTaskConfig],
    source: TrainingSource | None,
    rules: Mapping[str, FinetuneRuleItem] | None,
    shared_links: Mapping[str, SharedGroup] | None,
    observed: dict[str, list[str] | None],
    *,
    amp: bool,
    run_on_chief: Callable[..., None],
    broadcast: Callable[[Any], Any],
) -> bool:
    """Calibrate tasks after resolving the output layout and return whether buffers changed."""
    specs = stat_file_specs_by_task(
        {key: config.stat_file_spec for key, config in configs.items()},
        list(configs),
    )

    def calibrate(task: TrainingTask) -> None:
        # Calibrate at model precision before the training AMP schedule starts.
        key = task.key
        # New elements need local statistics before transfer. Reciprocal
        # bounds depend on the final kernel and are sized in _calibrate_finetune.
        task.sample.defer_grid = rules is not None
        if source is None and shared_links:
            task.sample.after_merge = []
        with (
            precision_scope(torch.float32 if amp else None),
            open_stat_file(specs[key]) as path,
        ):
            task.model.compute_or_load_stat(
                sampled_func=task.sample,
                stat_file_path=path,
                preset_observed_type=_saved_observed_type(configs[key].model_params),
            )
            observed[key] = task.model.atomic_model.observed_type

    def measure_observed(task: TrainingTask) -> None:
        observed[task.key] = collect_observed_types(
            task.sample(), task.model.get_type_map()
        )

    changed = False
    broadcast_observed = False
    for key, task in wrapper.tasks.items():
        if source is None or (rules is not None and rules[key].has_new_type):
            changed = True
            broadcast_observed = True
            run_on_chief(
                partial(calibrate, task),
                operation=f"statistics initialization for task {key!r}",
            )
        elif (
            rules is not None
            and not rules[key].resuming
            and _saved_observed_type(configs[key].model_params) is None
        ):
            # Fine-tuning without new elements still recalibrates output biases
            # on the target data, so record target coverage rather than stale
            # source metadata.
            broadcast_observed = True
            run_on_chief(
                partial(measure_observed, task),
                operation=f"observed element statistics for task {key!r}",
            )
    wrapper.record_observed_types(
        broadcast(observed) if broadcast_observed else observed
    )
    return changed


@torch.no_grad()
def _merge_and_calibrate(
    wrapper: TrainingObjective,
    shared_links: Mapping[str, SharedGroup],
    options: dict[str, Any],
) -> None:
    """Measure task outputs with the shared weights and pooled input moments."""
    wrapper.share_params(shared_links, resume=False, **options)
    with precision_scope(torch.float32):
        for task in wrapper.tasks.values():
            for measure in task.sample.after_merge or ():
                measure()
            task.sample.after_merge = None


def _share_statistics(
    wrapper: TrainingObjective,
    shared_links: Mapping[str, SharedGroup] | None,
    rules: Mapping[str, FinetuneRuleItem] | None,
    *,
    changed: bool,
    distributed: bool,
    is_chief: bool,
    run_on_chief: Callable[..., None],
) -> tuple[dict[str, Any], bool]:
    """Merge sampled moments and report whether this rank bound every group."""
    options = {}
    bound = False
    if shared_links:
        options = {
            "model_key_prob_map": {
                key: task.probability for key, task in wrapper.tasks.items()
            },
        }
        if changed:
            if rules is None:
                run_on_chief(
                    partial(_merge_and_calibrate, wrapper, shared_links, options),
                    operation="shared statistics merge",
                )
                bound = is_chief
            else:
                # Merge only environment moments for groups adding species so
                # each task transfers its own checkpoint weights independently.
                links = {
                    name: group
                    for name, group in shared_links.items()
                    if group.links[0].field == "descriptor"
                    and any(rules[ref.task].has_new_type for ref in group.links)
                }
                if links:
                    run_on_chief(
                        partial(
                            wrapper.merge_descriptor_statistics,
                            links,
                            options["model_key_prob_map"],
                        ),
                        operation="shared statistics merge",
                    )
    if distributed and changed:
        for task in wrapper.tasks.values():
            broadcast_model_stat(task.model)
    return options, bound


def bind_parameters(
    wrapper: TrainingObjective,
    configs: Mapping[str, TrainingTaskConfig],
    source: TrainingSource | None,
    rules: dict[str, FinetuneRuleItem] | None,
    shared_links: Mapping[str, SharedGroup] | None,
    *,
    changed: bool,
    distributed: bool,
    is_chief: bool,
    run_on_chief: Callable[..., None],
) -> None:
    """Bind shared tensors after calibration and before optimizer role selection."""
    options, bound = _share_statistics(
        wrapper,
        shared_links,
        rules,
        changed=changed,
        distributed=distributed,
        is_chief=is_chief,
        run_on_chief=run_on_chief,
    )
    spin_calibration: set[str] = set()
    transfers = {}
    owners: dict[str, str] | None = None
    if rules is not None:
        assert source is not None
        # Inherited rows replace the corresponding statistics. New species
        # retain their statistics from the target training data.
        transfers = {
            key: transfer_finetune_weights(
                source, task.model, configs[key].model_params, rules[key]
            )
            for key, task in wrapper.tasks.items()
        }
        binding = _finetune_binding(wrapper.model, rules, shared_links, transfers)
        owners = binding.owners
        spin_calibration = binding.spin
        run_on_chief(
            partial(
                _initialize_finetune_readouts,
                wrapper,
                rules,
                binding,
                options,
                transfers,
            ),
            operation="fine-tuning readout statistics",
        )
        if distributed:
            for fresh in transfers.values():
                for owner in fresh.long_range:
                    broadcast_model_stat(owner.long_range)

    if shared_links and not bound:
        wrapper.share_params(shared_links, resume=True, owners=owners, **options)
        if rules is not None:
            resolve_shared_transfers(wrapper.model, rules, transfers)
    del transfers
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

    if wrapper.multi_task:
        # A shared weight and its task increment receive slices of the same
        # backward buffer, but the optimizer updates their gradients separately.
        register_gradient_clone_hooks(
            parameter
            for task in wrapper.tasks.values()
            for parameter in branch_local_parameters(task.model)
        )
    else:
        # The single-model MoE increment repeats the shared weight's gradient.
        for parameter in branch_local_parameters(wrapper.model[DEFAULT_TASK_KEY]):
            parameter.requires_grad_(False)
    _freeze_descriptors(wrapper, source)


def _calibrate_finetune(
    wrapper: TrainingObjective,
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
        if rule.resuming:
            continue
        task = wrapper.tasks[key]
        run_on_chief(
            partial(
                change_model_out_bias,
                task.model,
                task.sample,
                bias_adjust_mode=(
                    "set-by-statistic" if rule.random_fitting else "change-by-statistic"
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


def _freeze_descriptors(
    wrapper: TrainingObjective, source: TrainingSource | None
) -> None:
    """Freeze entire descriptor trees after resolving shared parameter identities."""
    descriptors = [
        module
        for module in wrapper.modules()
        if isinstance(module, BaseDescriptor)
        and getattr(module, "trainable", True) is False
    ]
    # Contact histories are branch-local buffers, independent of optimizer flags.
    for descriptor in descriptors:
        clamp = getattr(descriptor, "contact_clamp", None)
        if clamp is None:
            continue
        if (
            source is not None
            and source.mode == "restart"
            and not isinstance(
                wrapper.train_infos.get("freeze_descriptor_contacts"), bool
            )
        ):
            raise ValueError(
                f"Cannot restart '{source.path}' without the contact freeze policy "
                "(freeze_descriptor_contacts). Use --init-model for weights alone."
            )
        clamp.frozen = wrapper.train_infos.setdefault(
            "freeze_descriptor_contacts", True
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


@dataclass(frozen=True)
class _FinetuneBinding:
    """Selected group owners and the task statistics to calibrate before training."""

    owners: dict[str, str]
    spin: set[str]
    fitting: set[str]
    long_range: set[str]
    merge: dict[str, SharedGroup]


def _first_owner(links: Sequence[SharedReference], candidates: set[str]) -> str | None:
    """Return the first group member eligible to supply shared weights."""
    for ref in links:
        if ref.task in candidates:
            return ref.task
    return None


def _descriptor_group_owner(
    models: Mapping[str, torch.nn.Module],
    links: Sequence[SharedReference],
    *,
    spin: set[str],
    new_tasks: set[str],
) -> str | None:
    """Select the descriptor source at the group's lowest sharing level."""
    eligible = eligible_owners(models, links)
    keys = {ref.task for ref in eligible}
    # An inherited magnetic reference takes precedence over calibration
    # from spin-free conversions. Otherwise pool the converted tasks.
    inherited = keys - spin
    if inherited:
        spin.difference_update(keys)
    preferred = inherited or keys
    return _first_owner(eligible, preferred - new_tasks or preferred)


def _assign_case_codes(
    models: Mapping[str, torch.nn.Module],
    fresh: list[str],
    *,
    inherited: tuple[str, ...] = (),
    group: str | None = None,
    charge: bool = False,
) -> None:
    """Keep distinct initial codes and reserve inherited columns on each network."""
    parts = {
        key: [
            part
            for part in learned_atomic_models(models[key].atomic_model)
            if getattr(part.fitting_net, "dim_case_embd", 0)
            and (not charge or part.long_range is not None)
        ]
        for key in (*inherited, *fresh)
    }
    widths = {
        key: {part.fitting_net.dim_case_embd for part in terms} or {0}
        for key, terms in parts.items()
    }
    dimensions = set.union(*widths.values())
    if len(dimensions) != 1:
        raise ValueError(
            f"All tasks must use the same fitting_net.dim_case_embd. Got {widths}."
        )
    dimension = dimensions.pop()
    if not dimension:
        return

    def codes(keys: Iterable[str]) -> set[tuple[float, ...]]:
        result = set()
        for key in keys:
            for part in parts[key]:
                head = part.long_range.charge_net if charge else part.fitting_net
                result.add(tuple(to_numpy_array(head.case_embd).tolist()))
        return result

    def one_hot(code: tuple[float, ...]) -> bool:
        return code.count(0.0) == dimension - 1 and 1.0 in code

    reserved = codes(inherited)
    # Only a fresh charge readout can have a code from its local fitting.
    # A newly initialized fitting's zero vector leaves every column unused.
    if charge:
        initial = codes(fresh)
        if (
            len(initial) == len(fresh)
            and all(map(one_hot, initial))
            and reserved.isdisjoint(initial)
        ):
            return
    occupied = {code.index(1.0) for code in reserved if one_hot(code)}
    required = len(fresh) + len(occupied)
    if required > dimension:
        label = f"shared readout {group!r}" if group is not None else "the model"
        raise ValueError(
            f"dim_case_embd={dimension} is too small for {label}. "
            f"At least {required} columns are required for distinct case indices."
        )
    available = (index for index in range(dimension) if index not in occupied)
    for key in sorted(fresh):
        index = next(available)
        for part in parts[key]:
            owner = part.long_range if charge else part
            owner.set_case_embd(index)


def _finetune_binding(
    models: Mapping[str, torch.nn.Module],
    rules: Mapping[str, FinetuneRuleItem],
    groups: Mapping[str, SharedGroup] | None,
    transfers: Mapping[str, TaskTransfer],
) -> _FinetuneBinding:
    """Choose group owners once after transferring each task's weights.

    The optimizer, sampling, checkpoint and stored link lists retain task and
    group order. Selected owners are passed directly to parameter binding.
    """
    owners: dict[str, str] = {}
    spin = {key for key, rule in rules.items() if rule.convert_to_native_spin}
    fitting = {key for key, fresh in transfers.items() if fresh.fitting}
    long_range = {key for key, fresh in transfers.items() if fresh.long_range}
    new_kernels = {key for key, fresh in transfers.items() if fresh.kernel_changed}
    new_tasks = {key for key, rule in rules.items() if rule.random_fitting}
    merge: dict[str, SharedGroup] = {}
    charge_groups = []
    for name, group in (groups or {}).items():
        links = group.links
        field = links[0].field
        if field == "descriptor":
            chosen = _descriptor_group_owner(
                models, links, spin=spin, new_tasks=new_tasks
            )
            if chosen is not None:
                owners[name] = chosen
        elif field in ("fitting_net", "long_range"):
            if any(
                ref.field != field or ref.index is not None or ref.level != 0
                for ref in links
            ):
                continue
            # RANDOM assigns a new case code even when an MoE fitting keeps
            # its shared weights. Long-range networks can be new on their own.
            if field == "fitting_net":
                new, pending = new_tasks, fitting
            else:
                new = pending = long_range
            keys = [ref.task for ref in links]
            fresh = [key for key in keys if key in new]
            candidates = set(keys) - new
            if field == "long_range":
                if fresh:
                    charge_groups.append((name, fresh, tuple(candidates)))
                # A retained kernel and charge network take precedence over
                # a retained charge network paired with an untrained kernel.
                candidates = candidates - new_kernels or candidates
            elif fresh:
                _assign_case_codes(
                    models, fresh, inherited=tuple(candidates), group=name
                )
            if candidates:
                pending.difference_update(fresh)
                chosen = _first_owner(links, candidates)
                if chosen is not None:
                    owners[name] = chosen
            elif fresh[0] in pending:
                merge[name] = group
    # Resolve charge readouts after all local codes, on every training rank.
    for readout in transfers.values():
        for owner in readout.long_range:
            owner.long_range.copy_case_embd(owner.fitting_net.case_embd)
    for name, fresh, inherited in charge_groups:
        _assign_case_codes(models, fresh, inherited=inherited, group=name, charge=True)
    return _FinetuneBinding(owners, spin, fitting, long_range, merge)


def _initialize_finetune_readouts(
    wrapper: TrainingObjective,
    rules: Mapping[str, FinetuneRuleItem],
    binding: _FinetuneBinding,
    share_kwargs: dict[str, Any],
    transfers: Mapping[str, TaskTransfer],
) -> None:
    """Calibrate new networks and pool their samples before final binding."""
    # Initialization for new elements already collects fitting moments.
    for key, task in wrapper.tasks.items():
        if key in binding.fitting and not rules[key].has_new_type:
            sampler = task.model.fitting_stat_sampler(task.sample)
            for part in transfers[key].fitting:
                part.fitting_net.compute_input_stats(
                    sampler, protection=part.data_stat_protect
                )
        for owner in transfers[key].long_range:
            if key in binding.long_range and not rules[key].has_new_type:
                owner.compute_long_range_network_stat(task.sample)
    if binding.merge:
        wrapper.share_params(binding.merge, resume=False, **share_kwargs)
