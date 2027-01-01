# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model components and statistics shared across tasks."""

from typing import (
    Any,
)

from deepmd.components import (
    canonical_descriptor_type,
)
from deepmd.dpmodel.registry import (
    installed_component,
)

# Level one shares the element embedding without the interaction blocks.
DESCRIPTOR_SHARING = dict.fromkeys(
    ("se_atten", "se_atten_v2", "se_e3_tebd", "dpa2", "dpa3", "unimol"), (0, 1)
)
FITTING_SHARING = {"unimol_pretrain": ()}


def shared_levels(kind: str, name: str | None) -> tuple[int, ...]:
    """Determine which portions of a component can have shared parameters."""
    if name is None:
        return (0,)
    extension = installed_component(kind, name)
    if extension is not None:
        return extension.constructor.shared_levels
    if kind == "descriptor":
        return DESCRIPTOR_SHARING.get(canonical_descriptor_type(name), (0,))
    return FITTING_SHARING.get(name, (0,))


def merge_statistic(base: Any, local: Any, ratio: float | None) -> Any:
    """Accumulate a task's contribution relative to the first sampled task.

    When the parameter owner has zero probability, the first positive
    contribution starts the accumulator. Its relative weight is undefined
    (``None``), since no sampled task has established a scale yet.
    """
    return local if ratio is None else base + local * ratio


def get_atomic_model_attr(model: Any, attr: str) -> Any | None:
    """Get an attribute from the unique learned component of an atomic model."""
    owner = _atomic_model_attr_owner(model.atomic_model, attr)
    return getattr(owner, attr) if owner is not None else None


def _atomic_model_attr_owner(atomic_model: Any, attr: str) -> Any | None:
    """Find an unambiguous component while leaving analytical children intact."""
    if hasattr(atomic_model, attr):
        return atomic_model
    owners = [
        owner
        for child in getattr(atomic_model, "models", ())
        if (owner := _atomic_model_attr_owner(child, attr)) is not None
    ]
    if len(owners) > 1:
        raise ValueError(
            f"The atomic-model composition has {len(owners)} components with {attr!r}; "
            "the requested shared component is ambiguous."
        )
    return owners[0] if owners else None
