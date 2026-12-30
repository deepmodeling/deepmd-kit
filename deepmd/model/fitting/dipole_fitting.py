# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.fitting.dipole_fitting import DipoleFitting as DipoleFittingDP

from .invar_fitting import (
    FittingModule,
)


class DipoleFitting(FittingModule, DipoleFittingDP):
    """Dipoles projected onto the descriptor basis."""
