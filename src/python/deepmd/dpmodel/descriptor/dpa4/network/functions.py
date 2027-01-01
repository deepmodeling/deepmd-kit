# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional implementations of the DPA4 equations."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
)
from types import (
    MappingProxyType,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )


@dataclass(frozen=True)
class DPA4Functions:
    """Functions selected for one evaluation plan, indexed by their live layers.

    A missing implementation leaves the corresponding array equation active.
    Geometry and precision depend on the derivative order of each invocation.
    """

    layers: Mapping[Any, Any] = field(default_factory=lambda: MappingProxyType({}))
    geometry: Callable | None = None
    wigner_runs: Callable | None = None
    roll_angles: Callable | None = None
    autocast_dtype: Callable | None = None
    checkpoint: bool = False

    def apply(self, layer: Any, *args: Any, **kwargs: Any) -> Any:
        """Use the selected operation when it covers the current operands."""
        operation = self.layers.get(layer)
        if operation is not None:
            result = operation(layer, *args, **kwargs)
            if result is not None:
                return result
        return layer(*args, **kwargs)


ARRAY_FUNCTIONS = DPA4Functions()
