# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.population import (
    PopulationFitting,
)

from .dp_model import (
    RaggedModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("population")
class PopulationModel(RaggedModel):
    """Atomic alpha and beta electron populations."""

    output_kind = "population"
    fitting_type = PopulationFitting
