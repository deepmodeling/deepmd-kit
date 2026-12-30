# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.density import DensityFittingNet as DensityFittingNetDP
from deepmd.pt_expt.common import (
    torch_module,
)

from .base_fitting import (
    BaseFitting,
)
from .invar_fitting import (
    SharesInvarParams,
)


@BaseFitting.register("density")
@torch_module
class DensityFittingNet(SharesInvarParams, DensityFittingNetDP):
    """Fit scalar electron density at query points."""
