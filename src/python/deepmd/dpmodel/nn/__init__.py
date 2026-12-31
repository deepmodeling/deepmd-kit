# SPDX-License-Identifier: LGPL-3.0-or-later
"""Network constructors for portable and executable components."""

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
