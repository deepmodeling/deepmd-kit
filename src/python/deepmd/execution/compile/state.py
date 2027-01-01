# SPDX-License-Identifier: LGPL-3.0-or-later
"""Live parameter and buffer slots for compiled model calls."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp as ContactClampDP,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


class StateSlot(NamedTuple):
    """One live parameter or buffer, bound once per owning module."""

    path: str
    storage: dict[str, torch.Tensor]
    name: str


def module_slots(
    module: torch.nn.Module,
) -> tuple[tuple[StateSlot, ...], tuple[str, ...]]:
    """Bind every parameter and buffer slot on unique child modules.

    Traversing ``named_modules`` visits each submodule once even when a
    collection exposes multiple views, while ``remove_duplicate=False``
    retains tied parameter and buffer attributes on distinct slots.
    """
    slots: list[StateSlot] = []
    parameter_names: list[str] = []
    for path, sub in module.named_modules():
        for name, _ in sub.named_parameters(recurse=False, remove_duplicate=False):
            qualified = f"{path}.{name}" if path else name
            slots.append(StateSlot(qualified, sub._parameters, name))
            parameter_names.append(qualified)
        for name, _ in sub.named_buffers(recurse=False, remove_duplicate=False):
            qualified = f"{path}.{name}" if path else name
            slots.append(StateSlot(qualified, sub._buffers, name))
    return tuple(slots), tuple(parameter_names)


def slot_values(slots: tuple[StateSlot, ...]) -> tuple[torch.Tensor, ...]:
    """Read the active branch after contact observation and bias updates."""
    return tuple(slot.storage[slot.name] for slot in slots)


@contextmanager
def bind_state(
    slots: tuple[StateSlot, ...], values: tuple[torch.Tensor, ...]
) -> Iterator[None]:
    """Bind FX inputs to the same module slots that supply runtime values."""
    originals = slot_values(slots)
    try:
        for slot, value in zip(slots, values, strict=True):
            slot.storage[slot.name] = value
        yield
    finally:
        for slot, value in zip(slots, originals, strict=True):
            slot.storage[slot.name] = value


# A bias adjustment can replace a tensor even in a single-task model. A
# composition can carry statistics on both the parent and its learned child.
_TASK_BUFFER_NAMES = frozenset(
    {
        "out_bias",
        "out_std",
        "bias_atom_e",
        "case_embd",
        "vacuum_charge_spin",
        "vacuum_spin",
        "reference_charge_spin",
    }
)


def branch_state_paths(models: tuple[torch.nn.Module, ...]) -> frozenset[str]:
    """Find the parameter and buffer slots that differ across compatible branches."""
    if len(models) < 2:
        return frozenset()
    bindings = [
        {slot.path: slot.storage[slot.name] for slot in module_slots(model)[0]}
        for model in models
    ]
    return frozenset(
        name
        for name in set().union(*bindings)
        if any(branch.get(name) is not bindings[0].get(name) for branch in bindings[1:])
    )


def task_slots(
    model: torch.nn.Module,
    *,
    joint: bool,
    branch_paths: frozenset[str] = frozenset(),
) -> tuple[StateSlot, ...]:
    """Pass task-local state or every tensor for a joint derivative trace."""
    slots, _ = module_slots(model)
    if joint:
        return slots
    return tuple(
        slot
        for slot in slots
        if slot.path in branch_paths
        or slot.name in _TASK_BUFFER_NAMES
        or (
            slot.name in ("edges", "start")
            and isinstance(
                model.get_submodule(slot.path.rpartition(".")[0]), ContactClampDP
            )
        )
    )
