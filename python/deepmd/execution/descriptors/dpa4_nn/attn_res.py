# SPDX-License-Identifier: LGPL-3.0-or-later
"""Depth-wise residual attention with a learned or input-dependent query."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.descriptor.dpa4_nn.attn_res import DepthAttnRes as DepthAttnResDP
from deepmd.execution.bindings.module import (
    Module,
)

from .norm import (
    ScalarRMSNorm,
)
from .so3 import (
    ChannelLinear,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


class DepthAttnRes(Module, DepthAttnResDP):
    """Bind the scalar attention maps and the optional learned query."""

    _key_norm_cls = ScalarRMSNorm
    _query_proj_cls = ChannelLinear

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if not self.input_dependent:
            yield self.adamw_pseudo_query, "adamw"
