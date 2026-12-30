# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the portable model definitions to differentiable implementations."""

from deepmd import (
    model,
)
from deepmd.dpmodel import model as dp
from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
from deepmd.model.descriptor import (
    BaseDescriptor,
)
from deepmd.model.fitting import (
    BaseFitting,
)
from deepmd.model.module import (
    check_graph_model,
)


class BaseModel(BaseModelDP, registry=BaseModelDP):
    """Registry and inference interface for PyTorch models."""

    _descriptor_base = BaseDescriptor
    _fitting_base = BaseFitting
    _validate_plugin = staticmethod(check_graph_model)

    @classmethod
    def _implementation(cls, definition: type) -> type | None:
        """Load only the production class of an exported portable definition."""
        name = definition.__name__
        if getattr(dp, name, None) is not definition:
            return None
        return getattr(model, name)
