# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch bindings for local, extended and flat model predictions."""

import torch

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.model.dp_model import (
    DPModelCommon,
)
from deepmd.pt_expt.common import (
    auto_wrapped_class,
)

from .make_model import (
    TorchModel,
)
from .model import (
    BaseModel,
)


class DPModel(DPModelCommon, TorchModel, BaseModel):
    """Construct the live PyTorch children without a serialization round trip."""

    atomic_model_cls = auto_wrapped_class(DPAtomicModel)
    forward = DPModelCommon.call
    forward_lower = DPModelCommon.call_lower


class RaggedModel(DPModel):
    """Evaluate graph models over concatenated frames with a flat node axis."""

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
        result = self.call_common_ragged(
            coord,
            atype,
            n_node,
            box,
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
