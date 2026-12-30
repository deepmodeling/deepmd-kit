# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-preservation tests for fitting-output reductions."""

import pytest

from deepmd.dpmodel.model.edge_transform_output import (
    fit_output_to_model_output_graph,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)

torch = pytest.importorskip("torch")


def _output_def(*, intensive: bool) -> FittingOutputDef:
    """Build the smallest reducible fitting definition used by these tests."""
    return FittingOutputDef(
        [
            OutputVariableDef(
                name="energy",
                shape=[1],
                reducible=True,
                r_differentiable=False,
                c_differentiable=False,
                intensive=intensive,
            )
        ]
    )


def test_mixed_precision_ghost_derivatives() -> None:
    """Fold two images of one owner into its FP32 force, virial and Hessian."""
    from deepmd.pt_expt.model.edge_transform_output import (
        fit_output_to_model_output_graph as torch_output,
    )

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
    result = torch_output(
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


@pytest.mark.parametrize("graph_ownership", [True, False])
def test_graph_torch_mask_count_uses_backend_dtype(graph_ownership: bool) -> None:
    """Only unmasked owned nodes contribute to the frame mean and its gradient."""
    n_local = torch.tensor([3, 1, 1, 0, 0], dtype=torch.int64, device="cpu")
    graph = NeighborGraph(
        n_local=n_local if graph_ownership else None,
        n_node=torch.tensor([4, 1, 1, 1, 0], dtype=torch.int64, device="cpu"),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty((0,), dtype=torch.bool, device="cpu"),
    )
    # The final three frames are fully masked, entirely halo, and empty.
    atomic = torch.tensor(
        [[1.0], [2.0], [9.0], [9.0], [6.0], [9.0], [9.0], [9.0]],
        dtype=torch.float32,
        device="cpu",
        requires_grad=True,
    )
    mask = torch.tensor([1, 1, 0, 1, 1, 0, 1, 0], dtype=torch.int32, device="cpu")

    result = fit_output_to_model_output_graph(
        {"energy": atomic},
        _output_def(intensive=True),
        graph,
        mask=mask,
        n_local=None if graph_ownership else n_local,
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(
        result, result.new_tensor([[1.5], [6.0], [0.0], [0.0], [0.0]])
    )
    (gradient,) = torch.autograd.grad(result.sum(), atomic)
    torch.testing.assert_close(
        gradient[:, 0], atomic.new_tensor([0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    )


def test_graph_torch_no_mask_intensive_reduction_stays_on_backend() -> None:
    """Per-frame node counts exclude padding and allow empty frames."""
    graph = NeighborGraph(
        n_node=torch.tensor([2, 1, 3, 0], dtype=torch.int64, device="cpu"),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty((0,), dtype=torch.bool, device="cpu"),
    )
    atomic = torch.tensor(
        [[1.0], [3.0], [6.0], [1.0], [2.0], [4.0], [9.0]],
        dtype=torch.float32,
        device="cpu",
    )

    result = fit_output_to_model_output_graph(
        {"energy": atomic}, _output_def(intensive=True), graph
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(
        result,
        torch.tensor(
            [[2.0], [6.0], [7.0 / 3.0], [0.0]], dtype=torch.float64, device="cpu"
        ),
    )


def test_graph_torch_extensive_reduction_stays_on_backend() -> None:
    """Exercise the graph extensive branch independently of intensive counts."""
    graph = NeighborGraph(
        n_node=torch.tensor([2, 1], dtype=torch.int64, device="cpu"),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty((0,), dtype=torch.bool, device="cpu"),
    )
    atomic = torch.tensor([[1.0], [3.0], [6.0]], dtype=torch.float32, device="cpu")

    result = fit_output_to_model_output_graph(
        {"energy": atomic}, _output_def(intensive=False), graph
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(
        result, torch.tensor([[4.0], [6.0]], dtype=torch.float64, device="cpu")
    )
