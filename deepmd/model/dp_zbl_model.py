# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.model.atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)

from .dp_model import (
    DPModel,
)


class DPZBLModel(DPModel):
    """Combine DP and ZBL atomic energies by a short-range switch."""

    output_kind = "ener"
    atomic_model_cls = DPZBLLinearEnergyAtomicModel
