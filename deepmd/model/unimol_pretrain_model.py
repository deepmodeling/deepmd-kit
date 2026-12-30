# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.model.atomic_model import (
    DPUniMolAtomicModel,
)

from .dp_model import (
    DPModel,
)


class UniMolPretrainModel(DPModel):
    """Uni-Mol v1 self-supervised pretraining."""

    output_kind = "unimol_pretrain"
    atomic_model_cls = DPUniMolAtomicModel
