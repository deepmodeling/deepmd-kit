# SPDX-License-Identifier: LGPL-3.0-or-later
"""Flat checkpoint variables of descriptor submodules."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.nn.network import (
    Identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    import numpy as np

    from deepmd.dpmodel import (
        NativeOP,
    )


def variables_with_prefix(
    variables: dict[str, np.ndarray], prefix: str
) -> dict[str, np.ndarray]:
    """Extract a child module's variables relative to its checkpoint prefix."""
    return {
        key[len(prefix) :]: value
        for key, value in variables.items()
        if key.startswith(prefix)
    }


def collect_module_variables(
    owner: NativeOP, names: Iterable[str], lists: Iterable[str] = ()
) -> dict[str, np.ndarray]:
    """Flatten configured modules and module lists under their state-dict names."""
    variables = {}

    def collect(name: str, module: Any) -> None:
        if module is not None and not isinstance(module, Identity):
            for key, value in module.serialize()["@variables"].items():
                variables[f"{name}.{key}"] = value

    for name in names:
        collect(name, getattr(owner, name))
    for name in lists:
        for index, layer in enumerate(getattr(owner, name) or ()):
            collect(f"{name}.{index}", layer)
    return variables


def restore_module(module: Any, variables: dict[str, np.ndarray], name: str) -> Any:
    """Restore the variables of a module under its checkpoint name."""
    record = module.serialize()
    record["@variables"] = variables_with_prefix(variables, f"{name}.")
    return type(module).deserialize(record)


def restore_module_variables(
    owner: NativeOP,
    variables: dict[str, np.ndarray],
    names: Iterable[str],
    lists: Iterable[str] = (),
) -> None:
    """Rebuild configured modules with the checkpoint variables and backend types."""
    for name in names:
        module = getattr(owner, name)
        if module is not None:
            setattr(owner, name, restore_module(module, variables, name))
    for name in lists:
        layers = getattr(owner, name)
        if layers is None:
            continue
        for index, layer in enumerate(layers):
            if layer is not None:
                layers[index] = restore_module(layer, variables, f"{name}.{index}")
