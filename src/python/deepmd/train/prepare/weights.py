# SPDX-License-Identifier: LGPL-3.0-or-later
"""Match the learned parts and element slots of pretrained and target models."""

import torch

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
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
    for name, source in sources.items():
        path = next(iter(targets)) if moved else name
        child = targets[path]
        check_element_slots(child, source, path, fresh_fitting=path in fresh_fitting)
        old_types, new_types = source.get_type_map(), child.get_type_map()
        if old_types != new_types:
            if sorted(old_types) != sorted(new_types):
                raise ValueError(
                    "Fine-tuning requires the same elements in corresponding learned "
                    f"sub-models after parent type_map alignment, got {old_types} "
                    f"and {new_types}."
                )
            source.change_type_map(new_types)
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

    # Analytical terms have their own element order even if no learned term
    # changes position. Match them separately before transferring their tables.
    for (_, source_part), (prefix, target_part) in zip(
        _analytical_parts(pretrained), _analytical_parts(target), strict=False
    ):
        if (
            type(source_part) is type(target_part)
            and source_part.get_type_map() == target_part.get_type_map()
        ):
            source_part.state_dict(destination=aligned, prefix=prefix)
    return aligned
