# SPDX-License-Identifier: LGPL-3.0-or-later
"""Persistent spherical grid transforms for DPA4."""

from deepmd.dpmodel.descriptor.dpa4_nn import (
    projection,
)
from deepmd.model.module import (
    Module,
)


class S2GridProjector(Module, projection.S2GridProjector):
    """Projection between S2 coefficients and spherical samples."""


class SO3GridProjector(Module, projection.SO3GridProjector):
    """Projection between Wigner-D coefficients and oriented frames."""
