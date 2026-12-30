# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.population import PopulationFitting as PopulationFittingDP

from .invar_fitting import (
    InvariantFittingModule,
)


class PopulationFitting(InvariantFittingModule, PopulationFittingDP):
    """Trainable alpha and beta population readout."""
