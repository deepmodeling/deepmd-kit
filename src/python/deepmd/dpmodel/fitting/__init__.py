# SPDX-License-Identifier: LGPL-3.0-or-later
from .base_fitting import (
    BaseFitting,
)
from .density import (
    DensityFittingNet,
)
from .dipole_fitting import (
    DipoleFitting,
)
from .dos_fitting import (
    DOSFittingNet,
)
from .dpa4_ener import (
    SeZMEnergyFittingNet,
)
from .ener_fitting import (
    EnergyFittingNet,
)
from .invar_fitting import (
    InvarFitting,
)
from .latent_charge import (
    LatentChargeFitting,
)
from .polarizability_fitting import (
    PolarFitting,
)
from .population import (
    PopulationFitting,
)
from .property_fitting import (
    PropertyFittingNet,
)
from .unimol_pretrain import (
    UniMolPretrainFitting,
)

# Only the original registered classes implement the built-in equations.
# A subclass may override the forward while retaining the same parameters.
BUILTIN_FITTINGS = frozenset(BaseFitting.get_plugins().values())

__all__ = [
    "BUILTIN_FITTINGS",
    "BaseFitting",
    "DOSFittingNet",
    "DensityFittingNet",
    "DipoleFitting",
    "EnergyFittingNet",
    "InvarFitting",
    "LatentChargeFitting",
    "PolarFitting",
    "PopulationFitting",
    "PropertyFittingNet",
    "SeZMEnergyFittingNet",
    "UniMolPretrainFitting",
]
