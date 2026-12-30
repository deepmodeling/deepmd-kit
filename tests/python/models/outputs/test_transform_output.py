# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ownership, fitting reductions and derivatives on a flat node axis."""

import numpy as np
import torch

from deepmd.dpmodel.model.edge_transform_output import (
    fit_output_to_model_output_graph as reference_output,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.execution.geometry.derivatives import (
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


def test_masked_frame_reductions() -> None:
    """Sums and means ignore the same excluded, halo and padded rows."""
    fields = FittingOutputDef(
        [
            OutputVariableDef("energy", [1], reducible=True),
            OutputVariableDef("property", [1], reducible=True, intensive=True),
        ]
    )
    # The final three frames are fully masked, entirely halo, and empty.
    counts = np.array([4, 1, 1, 1, 0])
    owned = np.array([3, 1, 1, 0, 0])
    mask = np.array([1, 1, 0, 1, 1, 0, 1, 1], dtype=np.int32)
    rows = np.array([1, 2, 9, 9, 6, 9, 9, np.nan], dtype=np.float32)[:, None]
    graph = NeighborGraph(
        n_node=counts,
        edge_index=np.empty((2, 0), dtype=np.int64),
        edge_vec=np.empty((0, 3), dtype=np.float32),
        edge_mask=np.empty(0, dtype=bool),
    )
    reference = reference_output(
        {"energy": rows, "property": rows}, fields, graph, mask=mask, n_local=owned
    )
    np.testing.assert_array_equal(reference["energy_redu"][:, 0], [3, 6, 0, 0, 0])
    np.testing.assert_array_equal(reference["property_redu"][:, 0], [1.5, 6, 0, 0, 0])

    graph = NeighborGraph(
        n_node=torch.tensor(counts, device="cpu"),
        n_local=torch.tensor(owned, device="cpu"),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty((0,), dtype=torch.bool, device="cpu"),
    )
    energy = torch.tensor(rows, device="cpu", requires_grad=True)
    value = torch.tensor(rows, device="cpu", requires_grad=True)
    result = fit_output_to_model_output_graph(
        {"energy": energy, "property": value},
        fields,
        graph,
        mask=torch.tensor(mask, device="cpu"),
    )
    for key in ("energy_redu", "property_redu"):
        assert result[key].dtype == torch.float64
        torch.testing.assert_close(result[key], torch.from_numpy(reference[key]))
    de, dv = torch.autograd.grad(
        result["energy_redu"].sum() + result["property_redu"].sum(), (energy, value)
    )
    torch.testing.assert_close(de[:, 0], energy.new_tensor([1, 1, 0, 0, 1, 0, 0, 0]))
    torch.testing.assert_close(dv[:, 0], value.new_tensor([0.5, 0.5, 0, 0, 1, 0, 0, 0]))

    # Without an exclusion mask the owned counts determine the denominator.
    unmasked = fit_output_to_model_output_graph(
        {"energy": energy, "property": value}, fields, graph, create_graph=False
    )
    total = unmasked["energy_redu"]
    torch.testing.assert_close(total[:, 0], total.new_tensor([12, 6, 9, 0, 0]))
    torch.testing.assert_close(
        unmasked["property_redu"][:, 0], total.new_tensor([4, 6, 9, 0, 0])
    )
