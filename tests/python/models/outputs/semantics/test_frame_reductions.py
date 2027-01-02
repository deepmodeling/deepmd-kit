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


def test_masked_frame_reductions() -> None:
    """Sums and means ignore the same excluded, halo and padded rows."""
    fields = FittingOutputDef(
        [
            OutputVariableDef("energy", [1], reducible=True),
            OutputVariableDef("property", [1], reducible=True, intensive=True),
        ]
    )
    # The final three frames are fully masked, entirely halo, and empty.
    counts = torch.tensor([4, 1, 1, 1, 0], device="cpu")
    owned = torch.tensor([3, 1, 1, 0, 0], device="cpu")
    mask = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1], dtype=torch.int32, device="cpu")
    rows = torch.tensor(
        [1, 2, 9, 9, 6, 9, 9, float("nan")], dtype=torch.float32, device="cpu"
    )[:, None]
    graph = NeighborGraph(
        n_node=counts,
        n_local=owned,
        edge_index=torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty((0,), dtype=torch.bool, device="cpu"),
    )
    energy = rows.clone().requires_grad_()
    value = rows.clone().requires_grad_()
    result = fit_output_to_model_output_graph(
        {"energy": energy, "property": value},
        fields,
        graph,
        mask=mask,
    )
    for key, expected in (
        ("energy_redu", [3, 6, 0, 0, 0]),
        ("property_redu", [1.5, 6, 0, 0, 0]),
    ):
        torch.testing.assert_close(
            result[key],
            torch.tensor(expected, dtype=torch.float64, device="cpu")[:, None],
            rtol=0,
            atol=0,
        )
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
