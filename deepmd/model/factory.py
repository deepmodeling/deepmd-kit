# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model construction from descriptor, fitting and atomic components."""

from deepmd.dpmodel.model.model_factory import (
    ModelFactory,
)
from deepmd.model import (
    atomic_model,
)
from deepmd.model.model import (
    BaseModel,
)

get_model = ModelFactory(BaseModel, atomic_model).get_model
