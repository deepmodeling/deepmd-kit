# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.model.base_model import (
    make_base_model,
)
from deepmd.pt_expt.common import (
    check_graph_model,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
)


class BaseModel(make_base_model()):
    """Registry and inference interface for PyTorch models."""

    _descriptor_base = BaseDescriptor
    _validate_plugin = staticmethod(check_graph_model)
