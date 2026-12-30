# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model construction from descriptor, fitting and atomic components."""

from deepmd.dpmodel import (
    atomic_model,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.model_factory import (
    ModelFactory,
)

get_model = ModelFactory(BaseModel, atomic_model).get_model
