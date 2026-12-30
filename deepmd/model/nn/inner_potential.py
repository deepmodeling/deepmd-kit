# SPDX-License-Identifier: LGPL-3.0-or-later
"""Analytical close-contact potential with registered pair tables."""

from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotential as InnerPotentialDP,
)
from deepmd.model.module import (
    Module,
)


class InnerPotential(Module, InnerPotentialDP):
    """Close-contact potential evaluated on the model device."""
