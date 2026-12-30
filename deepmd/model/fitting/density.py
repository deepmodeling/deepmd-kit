# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.density import DensityFittingNet as DensityFittingNetDP

from .invar_fitting import (
    InvariantFittingModule,
)


class DensityFittingNet(InvariantFittingModule, DensityFittingNetDP):
    """Fit scalar electron density at query points."""
