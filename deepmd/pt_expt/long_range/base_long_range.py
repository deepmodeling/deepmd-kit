# SPDX-License-Identifier: LGPL-3.0-or-later

import torch

from deepmd.dpmodel.long_range import (
    make_base_long_range,
)
from deepmd.pt_expt import (
    _load_plugins,
)

BaseLongRange = make_base_long_range(torch.Tensor)
BaseLongRange._plugin_loader = _load_plugins
