# SPDX-License-Identifier: LGPL-3.0-or-later
"""Match the learned parts and element slots of pretrained and target models."""

import torch

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor.unimol import (
    DescrptUniMol,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.model.expert_merge import (
    check_slot_elements,
)
from deepmd.train.prepare.inheritance import (
    match_learned_paths,
)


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
            same_head = type(source.fitting_net) is type(child.fitting_net)
            if path not in fresh_fitting and not same_head:
                raise ValueError(
                    f"Cannot transfer {path}fitting_net to a different task. "
                    "Set finetune_head='RANDOM' to retain the Uni-Mol encoder "
                    "and initialize the target fitting network."
                )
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
