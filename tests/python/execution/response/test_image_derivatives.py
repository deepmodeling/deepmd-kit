# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.response.edges import (
    fit_output_to_model_output_graph,
)


def test_mixed_precision_ghost_derivatives() -> None:
    """Fold two images of one owner into its FP32 force, virial and Hessian."""
    # The first two edges have different periodic displacements but identical
    # Cartesian derivatives. The third reverses the order of the owners.
    edges = torch.tensor(
        [[1, 0, 0], [-1, 1, 0], [0, 0, 1]],
        dtype=torch.float32,
        requires_grad=True,
        device="cpu",
    )
    graph = NeighborGraph(
        n_node=torch.tensor([2], device="cpu"),
        edge_index=torch.tensor([[0, 0, 1], [1, 1, 0]], device="cpu"),
        edge_vec=edges,
        edge_mask=torch.ones(3, dtype=torch.bool, device="cpu"),
    )
    weights = edges.new_tensor([[1, 2, 3], [2, 0, 1], [0, 1, 2]])
    projection = (edges * weights).sum().double()
    energy = torch.stack((projection.square() / 2, projection * 0)).reshape(2, 1)
    definition = OutputVariableDef(
        "energy",
        [1],
        reducible=True,
        r_differentiable=True,
        c_differentiable=True,
        r_hessian=True,
    )
    result = fit_output_to_model_output_graph(
        {"energy": energy},
        FittingOutputDef([definition]),
        graph,
        do_atomic_virial=True,
        hessian_layout=(torch.arange(2, device="cpu"), 2),
    )
    # At projection = 1 the energy gradient equals the projection gradient.
    # The Hessian is its outer product, including cross terms between images.
    gradient = edges.new_tensor([[3, 1, 2], [-3, -1, -2]])
    edge_virial = -weights[:, :, None] * edges.detach()[:, None, :]
    virial = torch.stack((edge_virial[0] + edge_virial[1], edge_virial[2]))
    torch.testing.assert_close(result["energy"], energy)
    torch.testing.assert_close(result["energy_redu"], energy.new_tensor([[0.5]]))
    torch.testing.assert_close(result["energy_derv_r"], -gradient[:, None])
    torch.testing.assert_close(result["energy_derv_c"], virial.reshape(2, 1, 9))
    torch.testing.assert_close(
        result["energy_derv_c_redu"], virial.sum(dim=0).reshape(1, 1, 9)
    )
    torch.testing.assert_close(
        result["energy_derv_r_derv_r"],
        torch.outer(gradient.flatten(), gradient.flatten())[None, None],
    )

    # An exact product still differentiates the force when only curvature
    # is requested. Each image receives its physical owner's displacement.
    probe = edges.new_tensor([1, 0, -2, 1, 2, 3]).reshape(2, 3, 1)
    projected = fit_output_to_model_output_graph(
        {"energy": energy},
        FittingOutputDef([definition]),
        graph,
        hvp_probes=probe,
        compute_force=False,
        compute_virial=False,
    )
    assert "energy_derv_r" not in projected and "energy_derv_c_redu" not in projected
    torch.testing.assert_close(
        projected["hvp"][..., 0], gradient * (gradient * probe[..., 0]).sum()
    )
