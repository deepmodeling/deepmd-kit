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
)

import numpy as np
import torch
from torch.utils.weak import (
    WeakIdRef,
)

from deepmd.dpmodel.array_api import (
    NativeOP,
)
from deepmd.dpmodel.nn.network import (
    WeightedLayer,
)


class BufferList(torch.nn.Module):
    """Hold tensors as persistent buffers behind the interface of a list.

    An index table moves with its module and enters the ``state_dict``, but no
    optimizer updates it, which makes it a buffer rather than a parameter. The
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


def _state_device(obj: torch.nn.Module, name: str) -> torch.device:
    """Keep replacements on the resident device after a module transfer."""
    from deepmd.execution.runtime.target import (
        parameter_device,
    )

    existing = obj._buffers.get(name)
    if existing is None:
        existing = obj._parameters.get(name)
    if existing is None:
        existing = next(chain(obj.parameters(), obj.buffers()), None)
    return parameter_device() if existing is None else existing.device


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


class Module(torch.nn.Module):
    """A production component sharing a portable implementation in its MRO.

    PyTorch initializes the module containers before passing the original
    arguments to the physical layer. Constructors bind individual fields at
    their definition so parameter identity and optimizer order are explicit.
    """

    call_super_init = True
    forward = NativeOP.__call__
    _module_list = torch.nn.ModuleList

    @staticmethod
    def _network_layers() -> Any:
        from deepmd.execution.layers import (
            network,
        )

        return network

    def _tensor(self, value: Any, name: str = "") -> torch.Tensor | None:
        if value is None or isinstance(value, torch.Tensor):
            return value
        from deepmd.execution.runtime.tensor import (
            to_torch_tensor,
        )

        return to_torch_tensor(np.asarray(value), device=_state_device(self, name))

    def _bind_buffer(self, name: str, value: Any, persistent: bool) -> None:
        if name in self.__dict__:
            delattr(self, name)
        self.register_buffer(name, self._tensor(value, name), persistent=persistent)

    def _weight(
        self, value: Any, trainable: bool, name: str = ""
    ) -> torch.nn.Parameter | None:
        if value is None or isinstance(value, torch.nn.Parameter):
            return value
        return torch.nn.Parameter(self._tensor(value, name), requires_grad=trainable)

    def _bind_parameter(self, name: str, value: Any, trainable: bool) -> None:
        if name in self.__dict__:
            delattr(self, name)
        self.register_parameter(name, self._weight(value, trainable, name))

    def _buffer_list(self, items: Iterable) -> BufferList:
        return BufferList(self._tensor(item) for item in items)

    def _parameter_list(
        self, items: Iterable, trainable: bool
    ) -> torch.nn.ParameterList:
        return torch.nn.ParameterList([self._weight(item, trainable) for item in items])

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


def _weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Include frozen linear and normalization weights stored as buffers."""
    weights = dict(module.named_parameters(remove_duplicate=False))
    for path, layer in module.named_modules(remove_duplicate=False):
        if isinstance(layer, WeightedLayer) and not layer.trainable:
            weights.update(layer.named_buffers(prefix=path, recurse=False))
    return weights


def matching_weights(
    target: torch.nn.Module, source: torch.nn.Module
) -> dict[str, torch.Tensor]:
    """Check the actual shared slots, including non-trainable weights."""
    weights = _weights(source)
    local = _weights(target)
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
    _bind_weights(target, deepcopy(_weights(target)))


def _bind_weights(target: torch.nn.Module, weights: dict[str, torch.Tensor]) -> None:
    for module in target.modules():
        if isinstance(module, Module):
            module._clear_inference_weights()
    for name, value in weights.items():
        path, _, slot = name.rpartition(".")
        setattr(target.get_submodule(path), slot, value)
