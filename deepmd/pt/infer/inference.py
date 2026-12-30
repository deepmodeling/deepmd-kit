# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)

import torch

from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.modifier import (
    get_data_modifier,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt_expt.checkpoint import (
    CheckpointPath,
    select_checkpoint_head,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    JIT,
)

if torch.__version__.startswith("2"):
    import torch._dynamo


class Tester:
    def __init__(
        self,
        model_ckpt: str | torch.nn.Module,
        head: str | None = None,
    ) -> None:
        """Load the selected checkpoint branch and its optional modifier."""
        state_dict, _, self.head = select_checkpoint_head(
            CheckpointPath.load(model_ckpt), head
        )
        self.multi_task = self.head is not None
        model_params = state_dict["_extra_state"]["model_params"]
        model_params.pop(
            "hessian_mode", None
        )  # wrapper Hessian to Energy model due to JIT limit
        self.model_params = deepcopy(model_params)
        from deepmd.pt_expt.kernels.utils import (
            kernel_target,
        )

        with kernel_target(env.DEVICE):
            self.model = get_model(model_params).to(env.DEVICE)
        self.modifier = None
        if "modifier" in model_params:
            modifier = get_data_modifier(model_params["modifier"]).to(env.DEVICE)
            if modifier.jitable:
                self.modifier = modifier

        # Model Wrapper
        self.wrapper = ModelWrapper(self.model)  # inference only
        if JIT:
            self.wrapper = torch.jit.script(self.wrapper)
        self.wrapper.load_state_dict(state_dict)
