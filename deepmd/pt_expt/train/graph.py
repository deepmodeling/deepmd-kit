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
from deepmd.pt_expt.execution.graph import (
    forward_graph,
    forward_hessian,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )


_FORCE = frozenset({"force"})
_HVP_ONLY = frozenset({"hvp"})
_MASK_ONLY: frozenset[str] = frozenset()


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
        if inputs["n_node"] is not None:
            raise ValueError("A full Hessian requires a rectangular atom axis")
        return forward_hessian(
            model,
            executor=executor,
            request=request,
            **{key: value for key, value in inputs.items() if key != "n_node"},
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

    # With no center labels, only the observed contacts and the normalization
    # mask come from the undisplaced geometry.
    center = _MASK_ONLY if request == _HVP_ONLY else request
    result = forward_graph(model, coord, request=center, **tensors)
    h = config.displacement
    assert h is not None
    products = []
    for direction in probes.unbind(-1):
        delta = h * direction.reshape_as(coord)
        minus = forward_graph(
            model, coord - delta, displaced=True, request=_FORCE, **tensors
        )["force"]
        plus = forward_graph(
            model, coord + delta, displaced=True, request=_FORCE, **tensors
        )["force"]
        products.append((minus - plus) / (2 * h))
    result["hvp"] = torch.stack(products, dim=-1)
    return result
