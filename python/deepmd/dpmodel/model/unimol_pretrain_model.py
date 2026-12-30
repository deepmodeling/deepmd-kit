# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model wrapper for Uni-Mol v1 self-supervised pretraining."""

from deepmd.dpmodel.atomic_model import (
    DPUniMolAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)


@BaseModel.register("unimol_pretrain")
class UniMolPretrainModel(DPModel):
    r"""Uni-Mol v1 molecular pretraining.

    Predicts the element of every corrupted atom, denoises the coordinates and
    predicts the clean pairwise distances, and reports the two norm
    regularisers of the backbone. Nothing here reduces to a frame total and
    nothing is differentiated with respect to the coordinates: this is
    representation learning, not a potential energy surface.
    """

    output_kind = "unimol_pretrain"
    atomic_model_cls = DPUniMolAtomicModel
