# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD-kit potentials for NVIDIA ALCHEMI Toolkit."""

from deepmd.execution.neighbor.nvalchemi.runtime import (
    configure_warp_quiet,
)

# Importing the toolkit initializes Warp.
configure_warp_quiet()
try:
    from .wrapper import (
        DeePMDModelWrapper,
    )
except ModuleNotFoundError as exc:
    if exc.name != "nvalchemi":
        raise
    raise ImportError(
        "Install deepmd-kit[nvalchemi] to use the NVIDIA ALCHEMI Toolkit."
    ) from exc

__all__ = ["DeePMDModelWrapper"]
