# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 self-supervised pretraining on complete molecules."""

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
    """Predict molecular targets at atom resolution.

    Enabled heads identify masked elements, denoise coordinates or predict
    clean pair distances. The model also reports two backbone norm
    regularizers. These outputs require neither energy reduction nor
    coordinate derivatives.
    """

    output_kind = "unimol_pretrain"
    atomic_model_cls = DPUniMolAtomicModel
