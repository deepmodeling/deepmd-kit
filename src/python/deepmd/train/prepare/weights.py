# SPDX-License-Identifier: LGPL-3.0-or-later
"""Match the learned parts and element slots of pretrained and target models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.assembly.expert_merge import (
    check_slot_elements,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.definition.records import (
    component_records,
)
from deepmd.dpmodel.descriptor.unimol.descriptor import (
    DescrptUniMol,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.nn.experts.configuration import (
    normalize_moe,
)
from deepmd.dpmodel.nn.experts.linear import (
    expert_parameter_names,
    is_expert_parameter,
)
from deepmd.train.prepare.inheritance import (
    match_learned_paths,
    validate_fitting_layout,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )

    import torch

    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )


def _component_path(name: str) -> str:
    """Keep the task name outside component-local parameter classification."""
    if name.startswith("model."):
        return name.removeprefix("model.").partition(".")[2]
    return name


def task_type_table(name: str) -> bool:
    """Identify tables derived from a task's type order and exclusions."""
    path = _component_path(name)
    return ".mapping_list." in path or path.endswith(".type_mask")


def iter_finetune_weights(
    state: Mapping[str, torch.Tensor],
    *,
    target: torch.nn.Module,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Select transferable state after aligning the source and target paths.

    Type tables follow the target task on initialization and fine-tuning.
    Fine-tuning also preserves the physical inputs declared by the target
    components. All of these buffers remain persistent for restoration.
    """
    constants = set()
    for path, component in target.named_modules(remove_duplicate=False):
        for attribute in getattr(component, "finetune_constants", ()):
            constants.add(f"{path}.{attribute}" if path else attribute)
    for name, value in state.items():
        if name not in constants and not task_type_table(name):
            yield name, value


def added_expert_banks(
    wrapper: TaskModels, tasks: Mapping[str, dict[str, Any]]
) -> Iterator[set[str]]:
    """Collect each component's additions to its recorded expert layout."""
    from deepmd.dpmodel.nn.experts.routing import (
        ExpertComponent,
    )

    for task, model in wrapper.model.items():
        if task not in tasks:
            continue
        components = {path: node for path, node, _ in component_records(tasks[task])}
        for path, component in model.named_modules(remove_duplicate=False):
            if (
                not isinstance(component, ExpertComponent)
                or not component.has_experts()
            ):
                continue
            # Virtual-site spin wraps the backbone above the atomic model.
            relative = path.partition("atomic_model.")[2]
            node = components.get(f"{relative}.")
            if node is None:
                continue
            source = normalize_moe(node.get("moe"))
            added = expert_parameter_names(component.moe) - expert_parameter_names(
                source
            )
            # Frozen expert layers persist the same weights as buffers.
            if added:
                yield {
                    f"model.{task}.{path}.{name}"
                    for name in component.state_dict()
                    if not added.isdisjoint(name.split("."))
                }


def learned_parts(model: torch.nn.Module) -> dict[str, DPAtomicModel]:
    """Index learned atomic models by their state dictionary prefixes."""
    return {
        f"{name}.": part
        for name, part in model.named_modules()
        if isinstance(part, DPAtomicModel)
    }


def _check_expert_layout(
    target: torch.nn.Module, source: torch.nn.Module, path: str
) -> None:
    """A plain network can seed an MoE, but inherited expert weights must fit."""
    old = source.expert_options().get("moe")
    if old is None:
        return
    new = target.expert_options().get("moe")
    if new is None:
        raise ValueError(
            f"{path} has pretrained expert weights. Retain moe or run dp moe-merge "
            "before fine-tuning."
        )
    check_slot_elements(target, source, path)
    if target.slot_elements() != source.slot_elements():
        raise ValueError(f"{path} requires matching moe.element slots.")
    if old["n_experts"] != new["n_experts"]:
        raise ValueError(
            f"{path} requires matching moe.n_experts, got {old['n_experts']} "
            f"in the source and {new['n_experts']} in the target."
        )
    if source.has_expert_router() and (
        old["router"] != new["router"]
        or source.router_reads_state() != target.router_reads_state()
    ):
        raise ValueError(f"{path} requires matching moe.router layout and inputs.")


def check_expert_layout(
    target: DPAtomicModel,
    source: DPAtomicModel,
    path: str,
    *,
    fresh_fitting: bool,
) -> None:
    """Check only components supplying pretrained weights, including hybrid leaves."""
    if source.descriptor.has_experts():
        leaves = set(source.descriptor.iter_leaf_descriptors())
        targets = dict(target.descriptor.named_modules())
        for name, leaf in source.descriptor.named_modules():
            if leaf not in leaves or not leaf.has_experts():
                continue
            location = path + "descriptor" + (f".{name}" if name else "")
            if name not in targets:
                raise ValueError(f"Target lacks the pretrained expert at {location}.")
            _check_expert_layout(targets[name], leaf, location)
    if not fresh_fitting:
        _check_expert_layout(
            target.fitting_net, source.fitting_net, path + "fitting_net"
        )


def _analytical_parts(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """List non-learned siblings in their relative composition order."""
    if not isinstance(model.atomic_model, LinearEnergyAtomicModel):
        return []
    return [
        (f"atomic_model.models.{index}.", child)
        for index, child in enumerate(model.atomic_model.models)
        if not isinstance(child, DPAtomicModel)
    ]


def _check_component_state(
    source: torch.nn.Module, target: torch.nn.Module, path: str
) -> None:
    """Require every inherited tensor, including weights stored as frozen buffers."""

    def network_keys(component: torch.nn.Module) -> set[str]:
        # Switching contact protection on or off changes the history buffers.
        # They transfer when both descriptors have a clamp, independently of
        # the learned feature layout.
        return {
            key
            for key, _ in iter_finetune_weights(
                component.state_dict(), target=component
            )
            if "contact_clamp" not in key.split(".")
        }

    previous = network_keys(source)
    current = network_keys(target)
    # The expert layout check covers every existing bank. A plain network
    # can seed additional banks initialized with zero contribution.
    missing = {key for key in current - previous if not is_expert_parameter(key)}
    removed = previous - current
    if missing or removed:
        raise ValueError(
            f"Incompatible inherited state at {path}: "
            f"missing {sorted(missing)}, unused {sorted(removed)}."
        )


def _check_descriptor(
    source: torch.nn.Module, target: torch.nn.Module, path: str
) -> None:
    """Check each feature segment in the order consumed by the readout."""
    old = tuple(source.iter_leaf_descriptors())
    new = tuple(target.iter_leaf_descriptors())
    if type(source) is not type(target) or len(old) != len(new):
        raise ValueError(f"Different descriptor layouts at {path}.")
    for index, (left, right) in enumerate(zip(old, new, strict=True)):
        if (
            type(left) is not type(right)
            or left.get_dim_out() != right.get_dim_out()
            or getattr(left, "type_one_side", None)
            != getattr(right, "type_one_side", None)
        ):
            raise ValueError(f"Incompatible feature segment {index} at {path}.")
    _check_component_state(source, target, path)


def _check_readout(source: torch.nn.Module, target: torch.nn.Module, path: str) -> None:
    """Match physical variables and layer roles even for equal-shaped projections."""
    old = [field.serialize() for field in source.output_def().values()]
    new = [field.serialize() for field in target.output_def().values()]
    if type(source) is not type(target) or old != new:
        raise ValueError(
            f"Cannot transfer {path} to a different task: "
            f"{source.output_kind} {old} versus {target.output_kind} {new}. "
            "Set finetune_head='RANDOM' to initialize the target readout."
        )
    validate_fitting_layout(vars(source), vars(target), path)


def aligned_finetune_state(
    pretrained: torch.nn.Module,
    target: torch.nn.Module,
    *,
    fresh_fitting: set[str],
) -> tuple[dict[str, torch.Tensor], tuple[DPAtomicModel, ...], bool]:
    """Return the aligned weights, new charge networks and whether a kernel changed."""
    sources = learned_parts(pretrained)
    targets = learned_parts(target)
    paths = match_learned_paths(targets, sources)

    # Parent statistics follow the external type map even if a learned child
    # uses a different order. A plain model owns both sets of tensors.
    aligned = {
        key: value
        for key, value in pretrained.state_dict().items()
        if not key.startswith("atomic_model.models.")
    }

    def copy_statistics(
        prefix: str, source: torch.nn.Module, child: torch.nn.Module
    ) -> None:
        rows = source_rows_for_target_types(source.get_type_map(), child.get_type_map())
        bias, std = source.remapped_output_stats(rows, child)
        aligned[prefix + "out_bias"] = bias
        aligned[prefix + "out_std"] = std

    if pretrained.get_type_map() != target.get_type_map():
        copy_statistics("atomic_model.", pretrained.atomic_model, target.atomic_model)
    new_charges = []
    new_kernels = []
    for path, name in paths.items():
        source = sources[name]
        child = targets[path]
        molecular = isinstance(source.descriptor, DescrptUniMol)
        if molecular != isinstance(child.descriptor, DescrptUniMol):
            raise ValueError(
                f"Uni-Mol transfer requires matching encoders at {path}descriptor, "
                f"got {type(source.descriptor).__name__} in the source and "
                f"{type(child.descriptor).__name__} in the target."
            )
        if molecular:
            source.descriptor.validate_encoder_target(child.descriptor)
        if path not in fresh_fitting:
            _check_readout(source.fitting_net, child.fitting_net, path + "fitting_net")
        check_expert_layout(child, source, path, fresh_fitting=path in fresh_fitting)
        # The charge network owns its task code and input moments, including
        # when frozen. The interaction kernel determines the reciprocal grid.
        if child.long_range is not None:
            if path in fresh_fitting or source.long_range is None:
                new_charges.append(child)
            elif type(child.long_range.kernel) is not type(source.long_range.kernel):
                new_kernels.append(path + "long_range.")
        types = child.get_type_map()
        if source.get_type_map() != types:
            source.change_type_map(types, model_with_new_type_stat=child)
        _check_descriptor(source.descriptor, child.descriptor, path + "descriptor")
        if path not in fresh_fitting:
            _check_component_state(
                source.fitting_net, child.fitting_net, path + "fitting_net"
            )
            if child.long_range is not None and source.long_range is not None:
                charges = path + "long_range.charge_net"
                old = source.long_range.charge_net
                new = child.long_range.charge_net
                _check_readout(old, new, charges)
                _check_component_state(old, new, charges)
        if source is pretrained.atomic_model and child is target.atomic_model:
            continue
        if source is pretrained.atomic_model or child is target.atomic_model:
            # A composition boundary moves only the network. Its source
            # statistics belong to the parent or to a separate child.
            for field in ("descriptor", "fitting_net", "long_range"):
                component = getattr(source, field)
                if component is not None:
                    component.state_dict(destination=aligned, prefix=path + field + ".")
        else:
            source.state_dict(destination=aligned, prefix=path)

    # Analytical output statistics belong to the child's element order.
    # Its input table is part of the target potential.
    for (_, source_part), (prefix, target_part) in zip(
        _analytical_parts(pretrained), _analytical_parts(target), strict=False
    ):
        if type(source_part) is type(target_part):
            copy_statistics(prefix, source_part, target_part)
    if new_kernels:
        omitted = tuple(
            prefix + field
            for prefix in new_kernels
            for field in ("kernel.", "k_grid_bounds")
        )
        aligned = {
            key: value for key, value in aligned.items() if not key.startswith(omitted)
        }
    return aligned, tuple(new_charges), bool(new_kernels)
