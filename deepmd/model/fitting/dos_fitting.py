# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.fitting.dos_fitting import DOSFittingNet as DOSFittingNetDP

from .invar_fitting import (
    FittingModule,
)


class DOSFittingNet(FittingModule, DOSFittingNetDP):
    """Density of states on a fixed energy grid."""
