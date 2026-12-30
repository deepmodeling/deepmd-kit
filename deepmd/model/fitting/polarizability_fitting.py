# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.fitting.polarizability_fitting import PolarFitting as PolarFittingDP

from .invar_fitting import (
    FittingModule,
)


class PolarFitting(FittingModule, PolarFittingDP):
    """Polarizabilities projected onto the descriptor basis."""
