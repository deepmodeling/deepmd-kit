# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit parameter ownership and versioned inference state."""

from collections.abc import (
    Callable,
    Iterable,
    Iterator,
)
from copy import (
    deepcopy,
)
from itertools import (
    chain,
)
from typing import (
    Any,
    Self,
)

import torch
from torch.utils.weak import (
    WeakIdRef,
)

from deepmd.dpmodel.nn.state.parameters import (
    parameter,
    state_tensor,
)
from deepmd.tensors.array_api import (
    NativeOP,
)


class BufferList(torch.nn.Module):
    """Hold tensors as persistent buffers behind the interface of a list.

    An index table moves with its module and enters the ``state_dict``, but no
    optimizer updates it, which makes it a buffer. The
    entries are registered under their positions, the keys a
    ``torch.nn.ParameterList`` uses.

    Parameters
    ----------
    tensors : Iterable[torch.Tensor]
        The entries, in order.
    """

    def __init__(self, tensors: Iterable[torch.Tensor]) -> None:
        super().__init__()
        for index, tensor in enumerate(tensors):
            self.register_buffer(str(index), tensor)

    def __len__(self) -> int:
        return len(self._buffers)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._buffers[str(range(len(self))[index])]

    def __iter__(self) -> Iterator[torch.Tensor]:
        return iter(self._buffers.values())


def set_buffer(
    owner: torch.nn.Module, name: str, value: Any, *, persistent: bool = True
) -> None:
    """Place a buffer with its owner, preserving the device of an existing slot."""
    if name in vars(owner):
        delattr(owner, name)
    owner.register_buffer(name, state_tensor(owner, value, name), persistent=persistent)


def set_parameter(
    owner: torch.nn.Module, name: str, value: Any, *, trainable: bool = True
) -> None:
    """Register a weight or share an existing parameter by identity."""
    if name in vars(owner):
        delattr(owner, name)
    owner.register_parameter(
        name, parameter(owner, value, trainable=trainable, name=name)
    )


def buffer_list(owner: torch.nn.Module, items: Iterable) -> BufferList:
    """Register an ordered sequence of tensors on the owner's device."""
    return BufferList(state_tensor(owner, item) for item in items)


def parameter_list(
    owner: torch.nn.Module, items: Iterable, *, trainable: bool = True
) -> torch.nn.ParameterList:
    """Register ordered weights with the same training policy."""
    return torch.nn.ParameterList(
        [parameter(owner, item, trainable=trainable) for item in items]
    )


type TensorVersions = list[tuple[WeakIdRef, int, int]]


def tensor_versions(module: torch.nn.Module) -> TensorVersions | None:
    """Identify replacements, storage changes and updates without retaining weights."""
    from torch._subclasses.fake_tensor import (
        is_fake,
    )

    versions = []
    for tensor in chain(module.parameters(), module.buffers()):
        if tensor.is_inference() or is_fake(tensor):
            return None
        versions.append((WeakIdRef(tensor), tensor.data_ptr(), tensor._version))
    return versions


def cached_inference_weights[Packed](
    owner: torch.nn.Module,
    prepare: Callable[[], Packed],
    *,
    device: torch.device,
    layout: tuple[Any, ...],
) -> Packed:
    """Reuse one set of derived weights on an evaluation module.

    The layout identifies non-tensor choices, including requested
    features. The derived tensors stay outside the persistent state.
    """
    versions = None if owner.training else tensor_versions(owner)
    if versions is None:
        owner.__dict__.pop("_inference_weights", None)
        return prepare()
    stamp = (device, layout, versions)
    entry = owner.__dict__.get("_inference_weights")
    if entry is not None and entry[0] == stamp:
        return entry[1]

    # Drop stale tensors before preparing another device or a wider layout.
    owner.__dict__.pop("_inference_weights", None)
    del entry
    weights = prepare()
    owner.__dict__["_inference_weights"] = (stamp, weights)
    return weights


class SharedState(torch.nn.Module):
    """Preserve tensor identity on conversion of a model or a task collection."""

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        """Convert shared buffers and parameters once across all references."""
        if not recurse:
            return super()._apply(fn, recurse=recurse)
        slots: dict[torch.Tensor, list[tuple[torch.nn.Module, str]]] = {}
        for module in self.modules():
            for name, value in chain(
                module.named_parameters(recurse=False, remove_duplicate=False),
                module.named_buffers(recurse=False, remove_duplicate=False),
            ):
                slots.setdefault(value, []).append((module, name))
        shared = {value: uses for value, uses in slots.items() if len(uses) > 1}
        del slots
        converted = {}

        def convert(value: torch.Tensor) -> torch.Tensor:
            if value not in shared:
                return fn(value)
            if value not in converted:
                converted[value] = fn(value)
            return converted[value]

        super()._apply(convert)
        # PyTorch can wrap the same converted tensor in a distinct Parameter
        # at each location when the destination uses a different storage type.
        for (owner, name), *peers in shared.values():
            value = getattr(owner, name)
            for module, slot in peers:
                if getattr(module, slot) is not value:
                    setattr(module, slot, value)
        return self


class Module(torch.nn.Module):
    """Own parameters, persistent buffers and derived inference values.

    Constructors register individual fields in optimizer order.
    Derived weights are local to each module and never enter a checkpoint.
    """

    call_super_init = True
    forward = NativeOP.__call__

    def __getstate__(self) -> dict[str, Any]:
        """A copy derives its own weights from its own tensors."""
        state = super().__getstate__()
        state.pop("_inference_weights", None)
        return state

    def _clear_inference_weights(self) -> None:
        """Discard inference tensors derived from the current weights."""
        self.__dict__.pop("_inference_weights", None)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "Module":
        """Invalidate derived weights when tensor storage or precision changes."""
        super()._apply(fn, recurse=recurse)
        self._clear_inference_weights()
        return self

    def train(self, mode: bool = True) -> "Module":
        if mode:
            self._clear_inference_weights()
        return super().train(mode)

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        self._clear_inference_weights()
        # Configuration-derived arrays belong to the target configuration
        # even if an archive includes them among persistent tensors.
        for name in self._non_persistent_buffers_set:
            state_dict.pop(prefix + name, None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def matching_weights(
    target: torch.nn.Module, source: torch.nn.Module
) -> dict[str, torch.Tensor]:
    """Check the actual shared slots, including non-trainable weights."""
    weights = dict(source.named_parameters(remove_duplicate=False))
    local = dict(target.named_parameters(remove_duplicate=False))
    if weights.keys() != local.keys():
        raise ValueError(
            "Shared modules require matching parameter names. "
            f"Unmatched slots: {sorted(weights.keys() ^ local.keys())}."
        )
    for name, value in weights.items():
        current = local[name]
        if (
            type(current) is not type(value)
            or current.shape != value.shape
            or current.dtype != value.dtype
            or current.requires_grad != value.requires_grad
        ):
            raise ValueError(
                f"Shared parameter {name!r} requires matching shape, "
                f"precision and trainability. Expected {tuple(value.shape)}, "
                f"{value.dtype}, requires_grad={value.requires_grad}, got "
                f"{tuple(current.shape)}, {current.dtype}, "
                f"requires_grad={current.requires_grad}."
            )
    return weights


def share_parameters(target: torch.nn.Module, source: torch.nn.Module) -> None:
    """Bind the registered weights of matching modules, preserving local state.

    Each parameter slot keeps its position in the target. Replacing a module
    instead would also replace its buffers, training mode and execution caches.
    """
    _bind_weights(target, matching_weights(target, source))


def unshare_parameters(target: torch.nn.Module) -> None:
    """Give a snapshot independent weights, retaining aliases within the snapshot."""
    weights = dict(target.named_parameters(remove_duplicate=False))
    _bind_weights(target, deepcopy(weights))


def _bind_weights(target: torch.nn.Module, weights: dict[str, torch.Tensor]) -> None:
    for module in target.modules():
        if isinstance(module, Module):
            module._clear_inference_weights()
    for name, value in weights.items():
        path, _, slot = name.rpartition(".")
        setattr(target.get_submodule(path), slot, value)
