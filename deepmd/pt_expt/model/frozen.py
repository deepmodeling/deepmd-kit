# SPDX-License-Identifier: LGPL-3.0-or-later
import json

import torch

from deepmd.dpmodel.model.frozen import FrozenModel as FrozenModelDP
from deepmd.pt_expt.checkpoint import (
    load_model_state,
)
from deepmd.pt_expt.common import (
    torch_module,
)

from .model import (
    BaseModel,
)


@BaseModel.register("frozen")
@torch_module
class FrozenModel(FrozenModelDP):
    """Use the restored model's weights and physical interface for prediction."""

    @staticmethod
    def _load_model(model_file: str) -> torch.nn.Module:
        if model_file.endswith(".pt"):
            from .checkpoint import (
                restore_checkpoint,
            )

            selected = restore_checkpoint(
                load_model_state(model_file), require_head=True
            )
            model = selected.model
            params = selected.params
        else:
            from deepmd.infer.reader import (
                read_model,
            )
            from deepmd.pt_expt.export.serialization import (
                deserialize_model,
            )

            record = read_model(model_file)
            model = deserialize_model(record)
            params = record.get("model_def_script") or {}
        model.model_def_script = json.dumps(params)
        return model.eval()
