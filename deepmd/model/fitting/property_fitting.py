# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.fitting.property_fitting import (
    PropertyFittingNet as PropertyFittingNetDP,
)

from .invar_fitting import (
    InvariantFittingModule,
)


class PropertyFittingNet(InvariantFittingModule, PropertyFittingNetDP):
    """Scalar or vector property readout from invariant features."""
