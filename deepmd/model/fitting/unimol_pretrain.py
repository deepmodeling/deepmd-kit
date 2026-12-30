# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.fitting.unimol_pretrain import (
    UniMolPretrainFitting as UniMolPretrainFittingDP,
)
from deepmd.model.descriptor.unimol_nn import (
    DistanceHead,
    MaskLMHead,
    NonLinearHead,
)
from deepmd.model.module import (
    Module,
)


class UniMolPretrainFitting(Module, UniMolPretrainFittingDP):
    """PyTorch pretraining heads for Uni-Mol."""

    _lm_head_cls = MaskLMHead
    _coord_head_cls = NonLinearHead
    _distance_head_cls = DistanceHead
