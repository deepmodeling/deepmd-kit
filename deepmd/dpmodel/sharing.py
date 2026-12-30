# SPDX-License-Identifier: LGPL-3.0-or-later
"""Locate learned components inside a composite atomic model."""

from typing import (
    Any,
)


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
