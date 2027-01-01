# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom prediction, output statistics and atomic model compositions."""

from .base_atomic_model import (
    BaseAtomicModel,
)
from .dp_atomic_model import (
    DPAtomicModel,
)
from .inner_potential import (
    InnerPotential,
    InnerPotentialAtomicModel,
)
from .linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
    LinearEnergyAtomicModel,
)
from .pairtab_atomic_model import (
    PairTabAtomicModel,
)
from .unimol_atomic_model import (
    DPUniMolAtomicModel,
)

BUILTIN_ATOMIC_MODELS = frozenset(BaseAtomicModel.get_plugins().values())

__all__ = [
    "BUILTIN_ATOMIC_MODELS",
    "BaseAtomicModel",
    "DPAtomicModel",
    "DPUniMolAtomicModel",
    "DPZBLLinearEnergyAtomicModel",
    "InnerPotential",
    "InnerPotentialAtomicModel",
    "LinearEnergyAtomicModel",
    "PairTabAtomicModel",
]
