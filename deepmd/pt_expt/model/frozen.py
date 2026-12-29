# SPDX-License-Identifier: LGPL-3.0-or-later
import json

import torch

from deepmd.dpmodel.model.frozen import FrozenModel as FrozenModelDP
from deepmd.pt_expt.checkpoint import (
    CheckpointPath,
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
        from deepmd.backend.backend import (
            Backend,
        )
        from deepmd.pt_expt.export.serialization import (
            deserialize_model,
        )

        record = None
        if model_file.endswith(".pt"):
            # The two PyTorch backends share this suffix. A native checkpoint
            # already restores the complete module, including its runtime flags.
            source = CheckpointPath(model_file)
            backend = Backend.detect_backend_by_model(source)
            if backend is Backend.get_backend("pt-expt"):
                from .checkpoint import (
                    restore_checkpoint,
                )

                selected = restore_checkpoint(
                    CheckpointPath.load(source), require_head=True
                )
                selected.model.model_def_script = json.dumps(selected.params)
                return selected.model.eval()
            if backend is Backend.get_backend("pt"):
                record = backend().serialize_hook(source, training=False)
        if record is None:
            record = Backend.read_model(model_file, training=False)
        model = deserialize_model(record)
        model.model_def_script = json.dumps(record.get("model_def_script") or {})
        return model.eval()
