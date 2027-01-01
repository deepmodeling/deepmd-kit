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

from deepmd.dpmodel.definition.precision import (
    numpy_dtype,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.nn.layers.network import (
    Identity,
)
from deepmd.dpmodel.nn.state.module import (
    parameter_list,
    set_buffer,
    set_parameter,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from deepmd.dpmodel.nn.state.module import (
        Module,
    )


def read_layer_record(
    data: dict[str, Any], name: str
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a version-one layer's configuration and flat arrays without mutation."""
    if data["@class"] != name:
        raise ValueError(f"Invalid class for {name}: {data['@class']}")
    check_version_compatibility(int(data["@version"]), 1, 1)
    return data["config"], data["@variables"]


def check_layout(owner: Any, variables: dict[str, np.ndarray], *names: str) -> None:
    """Reject coefficient tables that contradict the configured order."""
    for name in names:
        if not np.array_equal(variables[name], to_numpy_array(getattr(owner, name))):
            raise ValueError(f"{name} must match the configured degree layout")


def read_weight(variables: dict[str, np.ndarray], name: str, target: Any) -> np.ndarray:
    """Read one weight in the configured shape and storage precision."""
    if variables.get(name) is None:
        raise ValueError(f"Missing weight {name}")
    value = np.asarray(variables[name], dtype=numpy_dtype(target))
    expected = tuple(target.shape)
    if value.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {value.shape}")
    return value


def restore_parameter_list(
    owner: Any, variables: dict[str, np.ndarray], name: str
) -> None:
    """Restore an indexed family of weights in its configured order."""
    values = [
        read_weight(variables, f"{name}.{index}", target)
        for index, target in enumerate(getattr(owner, name))
    ]
    setattr(owner, name, parameter_list(owner, values, trainable=owner.trainable))


def restore_weights(
    owner: Any,
    variables: dict[str, np.ndarray],
    *names: str,
    buffers: tuple[str, ...] = (),
) -> None:
    """Restore floating-point arrays without permitting implicit broadcasting."""
    for name in (*names, *buffers):
        value = read_weight(variables, name, getattr(owner, name))
        if name in buffers:
            set_buffer(owner, name, value)
        else:
            set_parameter(owner, name, value, trainable=owner.trainable)


def _checkpoint_children(
    owner: Module, names: Iterable[str], lists: Iterable[str]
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
    owner: Module, names: Iterable[str], lists: Iterable[str] = ()
) -> dict[str, np.ndarray]:
    """Flatten children in checkpoint order, omitting standalone configuration."""
    variables = {}
    for name, module in _checkpoint_children(owner, names, lists):
        read = getattr(module, "_variables", None)
        child = read() if read is not None else module.serialize()["@variables"]
        variables.update({f"{name}.{key}": value for key, value in child.items()})
    return variables


def restore_module_variables(
    owner: Module,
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
        try:
            module._load_variables(by_child[name])
        except ValueError as error:
            raise ValueError(f"{name}.{error}") from error
