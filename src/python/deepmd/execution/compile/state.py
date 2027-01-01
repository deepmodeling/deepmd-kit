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


type StateSignature = tuple[
    tuple[int, torch.Size, tuple[int, ...], torch.dtype, torch.device, bool], ...
]


def state_signature(state: tuple[torch.Tensor, ...]) -> StateSignature:
    """Identify fixed state layouts and the partition of slots into aliases.

    FX sees one object when two names refer to the same tensor. Splitting
    or tying those names changes which slots a trace can read independently.
    A replacement with the same layout and aliasing needs no retracing.
    """
    owners: dict[int, int] = {}
    return tuple(
        (
            owners.setdefault(id(value), index),
            value.shape,
            value.stride(),
            value.dtype,
            value.device,
            value.requires_grad,
        )
        for index, value in enumerate(state)
    )


def lift_state(
    traced: torch.fx.GraphModule, state: tuple[torch.Tensor, ...]
) -> tuple[int, ...]:
    """Turn reads of registered tensors into positional inputs after the batch.

    The forward trace records views and packing operations on their source
    tensors. Match only exact objects, since unrelated constants and views
    can share storage. Rebuilding the derivative graph drops unused attributes.
    """
    if not state:
        return ()
    owners: dict[int, int] = {}
    for index, value in enumerate(state):
        owners.setdefault(id(value), index)
    graph = traced.graph
    first = next(node for node in graph.nodes if node.op != "placeholder")
    inputs: dict[int, torch.fx.Node] = {}
    for node in tuple(graph.nodes):
        if node.op != "get_attr" or not node.users:
            continue
        index = owners.get(id(getattr(traced, node.target)))
        if index is None:
            continue
        if index not in inputs:
            with graph.inserting_before(first):
                inputs[index] = graph.placeholder(f"state_{index}")
        node.replace_all_uses_with(inputs[index])
    for node in tuple(graph.nodes):
        if node.op == "get_attr" and not node.users:
            graph.erase_node(node)
    return tuple(inputs)
