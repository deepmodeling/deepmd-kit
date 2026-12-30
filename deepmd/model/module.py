# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit parameter ownership and versioned inference state."""

from collections.abc import (
    Callable,
    Iterable,
    Iterator,
)
from itertools import (
    chain,
)
from typing import (
    Any,
    TypeVar,
)

import numpy as np
import torch

from deepmd.dpmodel.common import (
    NativeOP,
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
    from deepmd.kernels.utils import (
        parameter_device,
    )

    existing = obj._buffers.get(name)
    if existing is None:
        existing = obj._parameters.get(name)
    if existing is not None:
        return existing.device
    for tensor in obj.parameters():
        return tensor.device
    for tensor in obj.buffers():
        if tensor is not None:
            return tensor.device
    return parameter_device()


def module_tensor_versions(module: torch.nn.Module) -> list[tuple[int, int]] | None:
    """Identify the current parameters and buffers without reading device data.

    Replacing a tensor changes its identity and an in-place update advances
    its version. Inference tensors have no version counter and cannot
    participate in a cache of derived weights.
    """
    versions = []
    for tensor in chain(module.parameters(), module.buffers()):
        if tensor.is_inference():
            return None
        versions.append((id(tensor), tensor._version))
    return versions


_Packed = TypeVar("_Packed")


def cached_inference_weights(
    owner: torch.nn.Module,
    prepare: Callable[[], _Packed],
    *,
    device: torch.device,
    layout: tuple[Any, ...],
    dependencies: tuple[torch.nn.Module, ...] = (),
) -> _Packed:
    """Reuse one set of derived weights on an evaluation module.

    The layout identifies all non-tensor choices, including requested
    features. Independent modules that contribute to the same packing,
    such as a pair potential, participate in the version check. Derived
    tensors are never registered as model parameters or buffers.
    """
    sources = (owner, *dependencies)
    key = []
    for module in sources:
        versions = None if module.training else module_tensor_versions(module)
        if versions is None:
            owner.__dict__.pop("_inference_weights", None)
            return prepare()
        key.append((id(module), versions))
    stamp = (device, layout, key)
    entry = owner.__dict__.get("_inference_weights")
    if entry is not None and entry[0] == stamp:
        return entry[1]

    # Drop stale tensors before preparing another device or a wider layout.
    owner.__dict__.pop("_inference_weights", None)
    del entry
    weights = prepare()
    owner.__dict__["_inference_weights"] = (stamp, weights)
    return weights


def check_graph_model(cls: type) -> None:
    """Require a model to implement the graph lower or delegate its full interface."""
    graph = getattr(cls, "forward_common_lower_graph", None)
    if (
        (not callable(graph) and not hasattr(cls, "graph_model"))
        or getattr(graph, "__isabstractmethod__", False)
        or any(
            callable(getattr(cls, method, None))
            for method in (
                "call_lower",
                "call_common_lower",
                "forward_lower",
                "forward_common_lower",
            )
        )
    ):
        raise TypeError(
            f"Model {cls.__name__} must implement forward_common_lower_graph "
            "without a fixed-width neighbor-list lower."
        )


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
        from deepmd.model.nn import (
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
        self.register_buffer(
            name,
            self._tensor(value, name),
            persistent=persistent
            and name not in getattr(type(self), "CONFIG_DERIVED_ARRAYS", ()),
        )

    def _weight(self, value: Any, trainable: bool) -> torch.nn.Parameter | None:
        if value is None or isinstance(value, torch.nn.Parameter):
            return value
        return torch.nn.Parameter(self._tensor(value), requires_grad=trainable)

    def _bind_parameter(self, name: str, value: Any, trainable: bool) -> None:
        if name in self.__dict__:
            delattr(self, name)
        self.register_parameter(name, self._weight(value, trainable))

    def _buffer_list(self, items: Iterable) -> BufferList:
        return BufferList(self._tensor(item) for item in items)

    def _parameter_list(
        self, items: Iterable, trainable: bool
    ) -> torch.nn.ParameterList:
        return torch.nn.ParameterList([self._weight(item, trainable) for item in items])

    def _clear_inference_weights(self) -> None:
        """Discard inference tensors derived from the current weights."""
        self.__dict__.pop("_inference_weights", None)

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
