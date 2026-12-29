# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-preservation tests for fitting-output reductions."""

import pytest

from deepmd.dpmodel.model.edge_transform_output import (
    fit_output_to_model_output_graph,
)
from deepmd.dpmodel.model.transform_output import (
    communicate_extended_output,
    fit_output_to_model_output,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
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


def test_dense_torch_extensive_reduction_stays_on_backend() -> None:
    """Dense reduction must not rely on NumPy-style ``Tensor.astype``."""
    atomic = torch.tensor([[[1.0], [2.0], [3.0]]], dtype=torch.float32, device="cpu")
    coord = torch.zeros((1, 3, 3), dtype=torch.float32, device="cpu")

    result = fit_output_to_model_output(
        {"energy": atomic}, _output_def(intensive=False), coord
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(
        result, torch.tensor([[6.0]], dtype=torch.float64, device="cpu")
    )


def test_dense_torch_mask_count_uses_energy_dtype() -> None:
    """Empty and excluded sites contribute neither values nor gradients."""
    atomic = torch.tensor(
        [[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]],
        dtype=torch.float32,
        device="cpu",
        requires_grad=True,
    )
    coord = torch.zeros((2, 3, 3), dtype=torch.float32, device="cpu")
    mask = torch.tensor([[True, True, False], [False, False, False]], device="cpu")

    result = fit_output_to_model_output(
        {"energy": atomic}, _output_def(intensive=True), coord, mask=mask
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(result, result.new_tensor([[1.5], [0.0]]))
    (gradient,) = torch.autograd.grad(result.sum(), atomic)
    torch.testing.assert_close(
        gradient[..., 0], atomic.new_tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    )


def test_dense_torch_no_mask_intensive_reduction_stays_on_backend() -> None:
    """Exercise the intensive reduction branch without a real-atom mask."""
    atomic = torch.tensor([[[1.0], [2.0], [4.0]]], dtype=torch.float32, device="cpu")
    coord = torch.zeros((1, 3, 3), dtype=torch.float32, device="cpu")

    result = fit_output_to_model_output(
        {"energy": atomic}, _output_def(intensive=True), coord
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(
        result, torch.tensor([[7.0 / 3.0]], dtype=torch.float64, device="cpu")
    )


def test_mixed_precision_ghost_derivatives() -> None:
    """Fold FP32 coordinate derivatives independently of FP64 pair energies."""
    energy = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64, device="cpu")
    definition = OutputVariableDef(
        "energy",
        [1],
        reducible=True,
        r_differentiable=True,
        c_differentiable=True,
        r_hessian=True,
    )
    force = torch.arange(9, dtype=torch.float32, device="cpu").reshape(1, 3, 1, 3)
    virial = torch.arange(27, dtype=torch.float32, device="cpu").reshape(1, 3, 1, 9)
    extended = {
        "energy": energy,
        "energy_redu": energy.sum(dim=1),
        "energy_derv_r": force,
        "energy_derv_c": virial,
        "energy_derv_r_derv_r": torch.outer(force.flatten(), force.flatten()).reshape(
            1, 1, 3, 3, 3, 3
        ),
    }
    result = communicate_extended_output(
        extended,
        ModelOutputDef(FittingOutputDef([definition])),
        torch.tensor([[0, 1, 0]], device="cpu"),
        do_atomic_virial=True,
    )
    local_force = torch.stack((force[:, 0] + force[:, 2], force[:, 1]), dim=1)
    local_virial = torch.stack((virial[:, 0] + virial[:, 2], virial[:, 1]), dim=1)
    torch.testing.assert_close(result["energy"], energy)
    torch.testing.assert_close(result["energy_derv_r"], local_force)
    torch.testing.assert_close(result["energy_derv_c"], local_virial)
    torch.testing.assert_close(result["energy_derv_c_redu"], virial.sum(dim=1))
    torch.testing.assert_close(
        result["energy_derv_r_derv_r"],
        torch.outer(local_force.flatten(), local_force.flatten())[None, None],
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
        n_node=torch.tensor([2, 1, 0], dtype=torch.int64, device="cpu"),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty((0,), dtype=torch.bool, device="cpu"),
    )
    atomic = torch.tensor(
        [[1.0], [3.0], [6.0], [9.0]], dtype=torch.float32, device="cpu"
    )

    result = fit_output_to_model_output_graph(
        {"energy": atomic}, _output_def(intensive=True), graph
    )["energy_redu"]

    assert isinstance(result, torch.Tensor)
    assert result.dtype is torch.float64
    torch.testing.assert_close(
        result, torch.tensor([[2.0], [6.0], [0.0]], dtype=torch.float64, device="cpu")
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
