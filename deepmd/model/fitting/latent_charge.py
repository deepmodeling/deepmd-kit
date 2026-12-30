# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.latent_charge import (
    LatentChargeFitting as LatentChargeFittingDP,
)
from deepmd.model.fitting.invar_fitting import (
    InvariantFittingModule,
)


class LatentChargeFitting(InvariantFittingModule, LatentChargeFittingDP):
    """Per-atom latent charges predicted from the invariant descriptor."""
