# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.population import (
    PopulationFitting,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)


@BaseModel.register("population")
class PopulationModel(DPModel):
    """Atomic alpha and beta electron populations."""

    output_kind = "population"
    fitting_type = PopulationFitting
