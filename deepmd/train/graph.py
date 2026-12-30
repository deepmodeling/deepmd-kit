# SPDX-License-Identifier: LGPL-3.0-or-later
"""Supervision with full and projected coordinate derivatives."""

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.config.loss import (
    HVPConfig,
)
from deepmd.execution.graph import (
    finite_difference_hvp,
    forward_graph,
)

if TYPE_CHECKING:
    from deepmd.execution.model import (
        ModelExecutor,
    )


@torch.enable_grad()
def forward_hessian_objective(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    labels: dict[str, torch.Tensor],
    config: HVPConfig | None,
    *,
    executor: "ModelExecutor | None" = None,
    request: frozenset[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the center targets and either a full Hessian or its projections."""
    if config is None:
        if "hessian" not in labels:
            raise ValueError("Full Hessian training requires a hessian label")
        return forward_graph(
            model, executor=executor, request=request, compute_hessian=True, **inputs
        )

    probes = labels["hvp_probe"]
    if inputs["do_atomic_virial"]:
        raise ValueError("HVP training supports frame virials only")
    tensors = {**inputs, "executor": executor}
    coord = tensors.pop("coord").detach()
    if probes.shape != (*inputs["atype"].shape, 3, config.num_probes):
        raise ValueError("loss.hvp expects one (3, num_probes) tensor per atom")
    if config.method == "exact":
        return forward_graph(model, coord, probes=probes, request=request, **tensors)

    assert config.displacement is not None
    return finite_difference_hvp(
        model,
        coord,
        probes=probes,
        displacement=config.displacement,
        request=request,
        **tensors,
    )
