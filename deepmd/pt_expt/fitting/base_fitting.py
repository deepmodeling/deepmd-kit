# SPDX-License-Identifier: LGPL-3.0-or-later

import torch

from deepmd.dpmodel.fitting import (
    make_base_fitting,
)
from deepmd.pt_expt import (
    _load_plugins,
)

BaseFitting = make_base_fitting(torch.Tensor, "forward")
BaseFitting._plugin_loader = _load_plugins
