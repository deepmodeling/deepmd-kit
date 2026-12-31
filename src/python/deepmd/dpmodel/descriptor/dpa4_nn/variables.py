# SPDX-License-Identifier: LGPL-3.0-or-later
"""Flat checkpoint variables of descriptor submodules."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.binding import (
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.network import (
    Identity,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from deepmd.dpmodel.array_api import (
        NativeOP,
    )


def check_layout(owner: Any, variables: dict[str, np.ndarray], *names: str) -> None:
    """Reject coefficient tables that contradict the configured order."""
    for name in names:
        if not np.array_equal(variables[name], to_numpy_array(getattr(owner, name))):
            raise ValueError(f"{name} must match the configured degree layout")


def restore_weights(
    owner: Any,
    variables: dict[str, np.ndarray],
    *names: str,
    buffers: tuple[str, ...] = (),
) -> None:
    """Restore floating-point arrays without permitting implicit broadcasting."""
    dtype = PRECISION_DICT[owner.precision.lower()]
    for name in (*names, *buffers):
        value = np.asarray(variables[name], dtype=dtype)
        expected = tuple(getattr(owner, name).shape)
        if value.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {value.shape}")
        if name in buffers:
            set_buffer(owner, name, value)
        else:
            set_parameter(owner, name, value, trainable=owner.trainable)


def variables_with_prefix(
    variables: dict[str, np.ndarray], prefix: str
) -> dict[str, np.ndarray]:
    """Extract a child module's variables relative to its checkpoint prefix."""
    return {
        key[len(prefix) :]: value
        for key, value in variables.items()
        if key.startswith(prefix)
    }


def _checkpoint_children(
    owner: NativeOP, names: Iterable[str], lists: Iterable[str]
) -> Iterator[tuple[str, Any]]:
    """Yield the active children in flat checkpoint order."""
    for name in names:
        module = getattr(owner, name)
        if module is not None and not isinstance(module, Identity):
            yield name, module
    for name in lists:
        for index, layer in enumerate(getattr(owner, name) or ()):
            if layer is not None and not isinstance(layer, Identity):
                yield f"{name}.{index}", layer


def collect_module_variables(
    owner: NativeOP, names: Iterable[str], lists: Iterable[str] = ()
) -> dict[str, np.ndarray]:
    """Flatten children in checkpoint order, omitting standalone configuration."""
    variables = {}
    for name, module in _checkpoint_children(owner, names, lists):
        read = getattr(module, "_variables", None)
        child = read() if read is not None else module.serialize()["@variables"]
        variables.update({f"{name}.{key}": value for key, value in child.items()})
    return variables


def restore_module_variables(
    owner: NativeOP,
    variables: dict[str, np.ndarray],
    names: Iterable[str],
    lists: Iterable[str] = (),
) -> None:
    """Load the flat checkpoint into the configured children and module lists."""
    lists = tuple(lists)
    children = dict(_checkpoint_children(owner, names, lists))
    by_child: dict[str, dict[str, np.ndarray]] = {name: {} for name in children}
    for key, value in variables.items():
        name, _, suffix = key.partition(".")
        if name in lists:
            index, _, suffix = suffix.partition(".")
            name = f"{name}.{index}"
        if name in by_child:
            by_child[name][suffix] = value
    for name, module in children.items():
        module._load_variables(by_child[name])
