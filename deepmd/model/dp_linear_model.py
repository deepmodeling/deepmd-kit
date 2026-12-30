# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.model.atomic_model import (
    LinearEnergyAtomicModel,
)

from .ener_model import (
    EnergyModel,
)


class LinearEnergyModel(EnergyModel):
    """Compose energy terms on one model interface and one neighbor graph."""

    atomic_model_cls = LinearEnergyAtomicModel
