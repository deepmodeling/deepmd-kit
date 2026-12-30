# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.population import PopulationFitting as PopulationFittingDP
from deepmd.pt_expt.common import (
    torch_module,
)

from .base_fitting import (
    BaseFitting,
)
from .invar_fitting import (
    SharesInvarParams,
)


@BaseFitting.register("population")
@torch_module
class PopulationFitting(SharesInvarParams, PopulationFittingDP):
    """Trainable alpha and beta population readout."""
