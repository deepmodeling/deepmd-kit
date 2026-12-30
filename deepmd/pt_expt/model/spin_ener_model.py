# SPDX-License-Identifier: LGPL-3.0-or-later
from .spin_model import (
    SpinModel,
)


class SpinEnergyModel(SpinModel):
    """Energy and magnetic forces from virtual spin sites."""

    model_type = "ener"
    forward = SpinModel.call
    forward_lower = SpinModel.call_lower
