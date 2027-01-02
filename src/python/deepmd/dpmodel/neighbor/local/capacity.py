# SPDX-License-Identifier: LGPL-3.0-or-later
"""Automatic neighbor capacity specifications."""

import math
from typing import (
    Protocol,
    Self,
)

from deepmd.dpmodel.composition.models.spin_types import (
    virtual_neighbor_slots,
)


class CapacityResolver(Protocol):
    """Resolve each declared neighborhood in its component's type order."""

    def child(
        self, key: str, index: int | None = None, *, type_map: list[str] | None = None
    ) -> Self: ...

    def capacity(
        self,
        config: dict,
        *,
        mixed_type: bool,
        field: str = "sel",
        cutoff: str = "rcut",
    ) -> int | list[int]: ...


def slot_layout(
    sel: int | list[int],
    mixed_type: bool,
    *,
    virtual: tuple[str, int] | None = None,
) -> list[int]:
    """Return effective quotas in descriptor slot order, including virtual types."""
    limits = [sel] if isinstance(sel, int) else sel
    if mixed_type:
        return [sum(limits)]
    if virtual is not None:
        kind, ntypes = virtual
        return virtual_neighbor_slots(kind, limits, ntypes)
    return limits


def automatic_capacity(count: int, ratio: float) -> int:
    """Discard the fractional part before rounding up to a multiple of four."""
    return 4 * ((int(count * ratio) + 3) // 4)


def parse_auto_sel_ratio(sel: str) -> float:
    """Read the multiplier of an automatic selection specification."""
    message = (
        "Expected 'auto' or 'auto:<factor>' with a positive finite factor, "
        f"got {sel!r}."
    )
    parts = sel.split(":") if isinstance(sel, str) else []
    if not parts or parts[0] != "auto" or len(parts) > 2:
        raise RuntimeError(message)
    if len(parts) == 1:
        return 1.1
    try:
        ratio = float(parts[1])
    except ValueError:
        raise ValueError(message) from None
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(message)
    return ratio
