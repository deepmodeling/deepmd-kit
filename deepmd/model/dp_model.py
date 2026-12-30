# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch bindings for rectangular and flat graph predictions."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.model.dp_model import (
    DPModelBase,
)
from deepmd.model.atomic_model import (
    DPAtomicModel,
)

from .make_model import (
    TorchModel,
)
from .model import (
    BaseModel,
)


class DPModel(DPModelBase, TorchModel, BaseModel):
    """Construct the live PyTorch children without a serialization round trip."""

    graph_exportable = True
    atomic_model_cls = DPAtomicModel
    forward = DPModelBase.call

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not self.full_graph_head and isinstance(self.atomic_model, DPAtomicModel):
            self.full_graph_head = self.atomic_model.fitting_net.full_graph_head
        self.ragged_batches = self.full_graph_head

    def forward_ragged(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return flat atomic and per-frame predictions for a frame-major batch."""
        from deepmd.execution.graph import (
            internal_graph_output,
        )

        result = internal_graph_output(
            self,
            coord,
            atype,
            box,
            n_node=n_node,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
            request=request,
        )
        return self._translate_eager_call(
            result, atype, do_atomic_virial=do_atomic_virial, request=request
        )
