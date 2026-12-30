# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.atomic_model import (
    DPUniMolAtomicModel,
)
from deepmd.dpmodel.model.unimol_pretrain_model import (
    UniMolPretrainModel as UniMolPretrainModelDP,
)
from deepmd.pt_expt.common import (
    auto_wrapped_class,
)

from .dp_model import (
    DPModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("unimol_pretrain")
class UniMolPretrainModel(DPModel):
    """Uni-Mol v1 self-supervised pretraining on the PyTorch-Exportable backend."""

    output_kind = "unimol_pretrain"
    atomic_model_cls = auto_wrapped_class(DPUniMolAtomicModel)
    forward = UniMolPretrainModelDP.call
