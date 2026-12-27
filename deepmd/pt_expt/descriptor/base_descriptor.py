# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor import (
    make_base_descriptor,
)
from deepmd.pt_expt import (
    _load_plugins,
)

BaseDescriptor = make_base_descriptor(torch.Tensor, "forward")
BaseDescriptor._plugin_loader = _load_plugins


class GraphLowerState:
    """Keep the task's selection of graph or bounded neighbors in checkpoints.

    The device buffer follows the model. The plain flag makes the decision
    constant during tracing, including when the model tensors are fake.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer(
            "graph_lower_disabled", torch.tensor(False, device="cpu", dtype=torch.bool)
        )

    def disable_graph_lower(self) -> None:
        super().disable_graph_lower()
        self.graph_lower_disabled.fill_(True)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        key = prefix + "graph_lower_disabled"
        if key not in state_dict:
            state_dict[key] = self.graph_lower_disabled.detach().clone()
        self._graph_lower_disabled = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
