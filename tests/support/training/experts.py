# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import torch

from deepmd import (
    checkpoint,
)
from deepmd.dpmodel.assembly.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.execution.binding.tracing import (
    model_structure_key,
)


def save_checkpoint(
    path: Path, models: BaseModel | dict[str, BaseModel], params: dict
) -> None:
    checkpoint.write(path, TaskModels(models, model_params=params))


def assert_same_output(actual: dict, expected: dict, atol: float = 1e-10) -> None:
    for key in ("energy", "atom_energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], atol=atol, rtol=1e-7)


def assert_task_sharing(models: dict[str, BaseModel]) -> None:
    assert model_structure_key(models["gas"]) != model_structure_key(models["bulk"])
    gas, bulk = (
        learned_atomic_models(models[key].atomic_model)[0] for key in ("gas", "bulk")
    )
    local = set(branch_local_parameters(models["gas"]))
    for name, parameter in gas.named_parameters():
        if parameter not in local:
            assert bulk.get_parameter(name) is parameter
    for mine, other in zip(
        branch_local_parameters(models["gas"]),
        branch_local_parameters(models["bulk"]),
        strict=True,
    ):
        assert mine is not other
