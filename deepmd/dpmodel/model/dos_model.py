# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.dos_fitting import (
    DOSFittingNet,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)


@BaseModel.register("dos")
class DOSModel(DPModel):
    r"""Atomic DOS model predicting :math:`D_{ik}=F_{\theta,k}(\mathcal D_i)`.

    The global DOS is :math:`D_k=\sum_iD_{ik}`.
    """

    output_kind = "dos"
    fitting_type = DOSFittingNet
