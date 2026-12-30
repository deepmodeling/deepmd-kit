# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 energy model registrations for portable fitting records."""

from .ener_model import (
    EnergyModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("dpa4_ener")
@BaseModel.register("sezm_ener")
class DPA4EnergyModel(EnergyModel):
    """Energy model for the DPA4/SeZM descriptor family."""
