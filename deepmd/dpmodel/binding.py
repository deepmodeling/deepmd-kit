# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit state declarations for shared NumPy and trainable components."""

from collections.abc import (
    Iterable,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
)


def layers(owner: Any) -> ModuleType:
    """Select the network constructors of a component or its class."""
    provider = getattr(owner, "_network_layers", None)
    if provider is not None:
        return provider()
    from deepmd.dpmodel.nn import (
        network,
    )

    return network


def set_buffer(owner: Any, name: str, value: Any, *, persistent: bool = True) -> None:
    """Store an array that follows its component without an optimizer slot."""
    bind = getattr(owner, "_bind_buffer", None)
    if bind is None:
        setattr(owner, name, value)
    else:
        bind(name, value, persistent)


def set_parameter(owner: Any, name: str, value: Any, *, trainable: bool = True) -> None:
    """Declare an optimizer parameter with the given training policy."""
    bind = getattr(owner, "_bind_parameter", None)
    if bind is None:
        setattr(owner, name, value)
    else:
        bind(name, value, trainable)


def set_module(owner: Any, name: str, child: Any) -> None:
    """Attach a child whose trainable state belongs to this component."""
    register = getattr(owner, "add_module", None)
    if register is None:
        setattr(owner, name, child)
    else:
        register(name, child)


def module_list(owner: Any, items: Iterable) -> Any:
    """Register ordered child modules with their numeric checkpoint keys."""
    return getattr(owner, "_module_list", list)(items)


def buffer_list(owner: Any, items: Iterable) -> Any:
    """Bind a sequence of persistent non-parameter tensors."""
    return getattr(owner, "_buffer_list", list)(items)


def parameter_list(owner: Any, items: Iterable, *, trainable: bool = True) -> Any:
    """Bind a sequence of homogeneous weight tensors."""
    bind = getattr(owner, "_parameter_list", None)
    if bind is None:
        return list(items)
    return bind(items, trainable)
