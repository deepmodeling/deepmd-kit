# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.property_fitting import (
    PropertyFittingNet,
)

from .dp_model import (
    RaggedModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("property")
class PropertyModel(RaggedModel):
    output_kind = "property"
    fitting_type = PropertyFittingNet
