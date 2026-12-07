# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

import numpy as np
import torch

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.fitting.dpa4_ener import (
    CaseFiLMConditioner as CaseFiLMConditionerDP,
)
from deepmd.dpmodel.fitting.dpa4_ener import GLUFittingNet as GLUFittingNetDP
from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMEnergyFittingNet as SeZMEnergyFittingNetDP,
)
from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMNetworkCollection as SeZMNetworkCollectionDP,
)
from deepmd.pt_expt.common import (
    promote_buffers,
    register_dpmodel_mapping,
    torch_module,
)
from deepmd.utils.task_embedding import (
    resolve_task_embedding,
)

from .base_fitting import (
    BaseFitting,
)
from .invar_fitting import (
    ExpertFittingParameters,
    SharesInvarParams,
)


@torch_module
class CaseFiLMConditioner(CaseFiLMConditionerDP):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._promote_parameters()

    def _promote_parameters(self) -> None:
        promote_buffers(self, self.PARAMETER_ATTRIBUTES, self.trainable)
        for name in self.PARAMETER_LIST_ATTRIBUTES:
            for parameter in getattr(self, name):
                parameter.requires_grad_(self.trainable)

    def set_variables(self, variables: dict[str, Any]) -> None:
        super().set_variables(variables)
        self._promote_parameters()

    def forward(self, case_embd: torch.Tensor) -> torch.Tensor:
        return self.call(case_embd)


@torch_module
class GLUFittingNet(GLUFittingNetDP):
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


register_dpmodel_mapping(
    GLUFittingNetDP,
    lambda v: GLUFittingNet.deserialize(v.serialize()),
)


@torch_module
class SeZMNetworkCollection(SeZMNetworkCollectionDP):
    NETWORK_TYPE_MAP: ClassVar[dict[str, type]] = {
        "sezm_fitting_network": GLUFittingNet,
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._module_networks = torch.nn.ModuleDict()
        super().__init__(*args, **kwargs)

    def __setitem__(self, key: int | tuple | str, value: Any) -> None:
        super().__setitem__(key, value)
        idx = self._convert_key(key)
        net = self._networks[idx]
        key_str = str(idx)
        if isinstance(net, torch.nn.Module):
            self._module_networks[key_str] = net
        elif key_str in self._module_networks:
            del self._module_networks[key_str]


register_dpmodel_mapping(
    SeZMNetworkCollectionDP,
    lambda v: SeZMNetworkCollection.deserialize(v.serialize()),
)


@BaseFitting.register("dpa4_ener")
@BaseFitting.register("sezm_ener")
@torch_module
class SeZMEnergyFittingNet(
    SharesInvarParams, ExpertFittingParameters, SeZMEnergyFittingNetDP
):
    def __init__(
        self, *args: Any, task_embedding: dict | None = None, **kwargs: Any
    ) -> None:
        config = resolve_task_embedding({**kwargs, "task_embedding": task_embedding})
        if config is not None:
            kwargs["dim_case_embd"] = config["dim"]
        super().__init__(*args, **kwargs)
        self.task_embedding = (
            config if config and config["type"] == "embedding" else None
        )
        self.task_table = None
        self.task_mlp = None
        if self.task_embedding is not None:
            dim = self.task_embedding["dim"]
            # Use the fitting seed without consuming the process-wide RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(
                    int(np.random.SeedSequence(self.seed).generate_state(1)[0])
                )
                self.task_table = torch.nn.Embedding(config["num_datasets"], dim).to(
                    self.case_embd
                )
                self.task_mlp = torch.nn.Sequential(
                    torch.nn.Linear(dim, dim),
                    torch.nn.Tanh(),
                    torch.nn.Linear(dim, dim),
                    torch.nn.Tanh(),
                ).to(self.case_embd)
            self.task_table.requires_grad_(all(self.trainable))
            self.task_mlp.requires_grad_(all(self.trainable))
        if task_embedding is not None:
            self.set_case_embd(0)

    def set_case_embd(self, case_idx: int) -> None:
        if self.task_embedding is None:
            super().set_case_embd(case_idx)
        else:
            if not 0 <= case_idx < self.task_table.num_embeddings:
                raise ValueError("Task index exceeds task_embedding.num_datasets")
            self.case_embd = np.array([case_idx], dtype=np.int64)

    def get_case_embedding(self) -> torch.Tensor | None:
        if self.task_embedding is None:
            return self.case_embd
        return self.task_mlp(self.task_table(self.case_embd)).reshape(-1)

    def adam_route_patterns(self) -> list[str]:
        return ["task_table.weight"] if self.task_embedding is not None else []

    def serialize(self) -> dict:
        # Portable models need only the selected, constant task code. Training
        # checkpoints retain the full nn.Embedding/MLP in the torch state_dict.
        data = super().serialize()
        data["@variables"]["case_embd"] = to_numpy_array(self.get_case_embedding())
        return data

    def fold_case_embedding(self) -> None:
        super().fold_case_embedding()
        self.task_embedding = self.task_table = self.task_mlp = None

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)
