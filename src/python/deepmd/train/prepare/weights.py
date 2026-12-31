# SPDX-License-Identifier: LGPL-3.0-or-later
"""Match the learned parts and element slots of pretrained and target models."""

import torch

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.model.expert_merge import (
    check_slot_elements,
)


def learned_parts(model: torch.nn.Module) -> dict[str, DPAtomicModel]:
    """Index learned atomic models by their state dictionary prefixes."""
    return {
        f"{name}.": part
        for name, part in model.named_modules()
        if isinstance(part, DPAtomicModel)
    }


def check_element_slots(
    target: DPAtomicModel,
    source: DPAtomicModel,
    path: str,
    *,
    fresh_fitting: bool,
) -> None:
    """Check expert slots only on components that supply pretrained weights."""
    check_slot_elements(target.descriptor, source.descriptor, path + "descriptor")
    if not fresh_fitting:
        check_slot_elements(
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
    for name, source in sources.items():
        path = next(iter(targets)) if moved else name
        child = targets[path]
        check_element_slots(child, source, path, fresh_fitting=path in fresh_fitting)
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
    return aligned
