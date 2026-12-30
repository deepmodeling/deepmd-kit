# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.property_fitting import (
    PropertyFittingNet,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)


@BaseModel.register("property")
class PropertyModel(DPModel):
    r"""Property model with type-dependent system reduction.

    Extensive properties use
    :math:`p=\sum_i p_i`.  Intensive properties use the configured intensive
    reduction (for example a normalized mean), as indicated by the output
    definition, rather than always summing atomic values.
    """

    output_kind = "property"
    fitting_type = PropertyFittingNet
