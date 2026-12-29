# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    ModuleType,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.make_base_descriptor import (
    GraphFeatures,
)
from deepmd.dpmodel.descriptor.se_atten_v2 import DescrptSeAttenV2 as DescrptSeAttenV2DP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.neighbor.selection import (
    UpdateSel,
)


@BaseDescriptor.register("se_atten_v2")
@torch_module
class DescrptSeAttenV2(DescrptSeAttenV2DP):
    """se_atten_v2 inherits from DPA1 in dpmodel, so compression reuses DPA1 methods."""

    _update_sel_cls = UpdateSel
    supports_fused_energy_only = True

    def graph_output_dtype(self, xp: Any, edge_dtype: torch.dtype) -> torch.dtype:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.graph_output_dtype(self, xp, edge_dtype)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        DescrptDPA1._promote_degree_gain(self)

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptSeAttenV2":
        obj = super().deserialize(data)
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        DescrptDPA1._promote_degree_gain(obj)
        return obj

    def share_params(self, *args: Any, **kwargs: Any) -> None:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.share_params(self, *args, **kwargs)

    def enable_compression(self, *args: Any, **kwargs: Any) -> None:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.enable_compression(self, *args, **kwargs)

    def _store_compress_data(self) -> None:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._store_compress_data(self)

    def _store_type_embd_data(self) -> None:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._store_type_embd_data(self)

    def call(self, *args: Any, **kwargs: Any) -> Any:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.call(self, *args, **kwargs)

    def supports_graph_export(self) -> bool:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.supports_graph_export(self)

    def _fused_eligible(self, *args: Any, **kwargs: Any) -> bool:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._fused_eligible(self, *args, **kwargs)

    def fused_energy_force_graph(self, *args: Any, **kwargs: Any) -> Any:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.fused_energy_force_graph(self, *args, **kwargs)

    # Graph-lower routing and the fused-kernel helpers it dispatches to,
    # forwarded to DescrptDPA1 so the accelerated CUDA / Triton / tabulated
    # graph paths serve se_atten_v2 rather than only the dpmodel reference.
    def call_graph(self, *args: Any, **kwargs: Any) -> GraphFeatures:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.call_graph(self, *args, **kwargs)

    def _call_graph_cuda(self, *args: Any, **kwargs: Any) -> GraphFeatures:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._call_graph_cuda(self, *args, **kwargs)

    def _call_graph_cuda_compress(self, *args: Any, **kwargs: Any) -> GraphFeatures:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._call_graph_cuda_compress(self, *args, **kwargs)

    def _call_graph_triton(self, *args: Any, **kwargs: Any) -> GraphFeatures:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._call_graph_triton(self, *args, **kwargs)

    def _call_graph_compress_reference(
        self, *args: Any, **kwargs: Any
    ) -> GraphFeatures:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._call_graph_compress_reference(self, *args, **kwargs)

    def _call_triton(self, *args: Any, **kwargs: Any) -> Any:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._call_triton(self, *args, **kwargs)

    def _call_compressed(self, *args: Any, **kwargs: Any) -> Any:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1._call_compressed(self, *args, **kwargs)

    @staticmethod
    def canonical_engine() -> ModuleType:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        return DescrptDPA1.canonical_engine()
