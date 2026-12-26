# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training graph selection and supervision with coordinate derivatives."""

from typing import (
    Any,
)

import torch

from deepmd.pt_expt.execution.graph import (
    forward_graph,
    forward_hessian,
)
from deepmd.pt_expt.model.graph_lower import (
    CompileScope,
    resolve_training_engine,
    training_outputs,
)
from deepmd.utils.loss import (
    HVPConfig,
)


def compile_scope(model: torch.nn.Module, device: torch.device) -> CompileScope:
    """Plan compilation before the trainer has sampled a batch."""
    route = resolve_training_engine(model, device=device)
    return CompileScope.MODEL if route is None else route.scope


@torch.enable_grad()
def forward_hessian_objective(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    labels: dict[str, torch.Tensor],
    config: HVPConfig | None,
) -> dict[str, torch.Tensor]:
    """Evaluate the center targets and either a full Hessian or its projections."""
    if config is None:
        if "hessian" not in labels:
            raise ValueError("Full Hessian training requires a hessian label")
        if inputs["n_node"] is not None:
            raise ValueError("A full Hessian requires a rectangular atom axis")
        return forward_hessian(
            model, **{key: value for key, value in inputs.items() if key != "n_node"}
        )

    probes = labels["hvp_probe"]
    if inputs["do_atomic_virial"]:
        raise ValueError("HVP training supports frame virials only")
    tensors = {key: val for key, val in inputs.items() if key != "do_atomic_virial"}
    coord = tensors.pop("coord").detach()
    if probes.shape != (*inputs["atype"].shape, 3, config.num_probes):
        raise ValueError("loss.hvp expects one (3, num_probes) tensor per atom")
    if config.method == "exact":
        return forward_graph(model, coord, probes=probes, **tensors)

    result = forward_graph(model, coord, **tensors)
    h = config.displacement
    assert h is not None
    products = []
    with training_outputs(frozenset({"force"})):
        for direction in probes.unbind(-1):
            delta = h * direction.reshape_as(coord)
            minus = forward_graph(model, coord - delta, displaced=True, **tensors)[
                "force"
            ]
            plus = forward_graph(model, coord + delta, displaced=True, **tensors)[
                "force"
            ]
            products.append((minus - plus) / (2 * h))
    result["hvp"] = torch.stack(products, dim=-1)
    return result
