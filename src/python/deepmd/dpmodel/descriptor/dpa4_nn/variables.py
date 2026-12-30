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
        Iterator,
    )

    import numpy as np

    from deepmd.dpmodel.array_api import (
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
    """Flatten configured modules and module lists under their state-dict names."""
    return {
        f"{name}.{key}": value
        for name, module in _checkpoint_children(owner, names, lists)
        for key, value in module.serialize()["@variables"].items()
    }


def restore_module_variables(
    owner: NativeOP,
    variables: dict[str, np.ndarray],
    names: Iterable[str],
    lists: Iterable[str] = (),
) -> None:
    """Load the flat checkpoint into the configured children and module lists."""
    for name, module in _checkpoint_children(owner, names, lists):
        module._load_variables(variables_with_prefix(variables, f"{name}."))
