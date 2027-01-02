# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.vesin import (
    is_vesin_torch_available,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.integration.packaging.wheel.check_cuda import (
    periodic_neighbor_search,
)
from tests.python.geometry.search.search_models import (
    _make_model,
)


@pytest.mark.cuda_default_ci
def test_periodic_neighbor_search() -> None:
    periodic_neighbor_search()


def _eval(
    model: EnergyModel, method: str, nf: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(0)
    coord = torch.tensor(
        rng.random((nf, 6, 3)) * 4.0, dtype=torch.float64, device=default_device()
    )
    atype = torch.tensor(
        [[0, 1, 1, 0, 1, 1]] * nf, dtype=torch.int64, device=default_device()
    )
    box = (
        (torch.eye(3, dtype=torch.float64, device=default_device()) * 6.0)
        .reshape(1, 3, 3)
        .expand(nf, 3, 3)
        .clone()
    )
    ret = forward_graph(model, coord, atype, box, method=method)
    return ret["energy"], ret["force"], ret["virial"]


_NV_REQUIRED = pytest.mark.skipif(
    not is_nv_available("cuda"),
    reason="nvalchemiops requires CUDA + nvalchemi-toolkit-ops",
)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(
            "vesin",
            marks=pytest.mark.skipif(
                not is_vesin_torch_available(default_device()),
                reason="Vesin is unavailable",
            ),
        ),
        pytest.param(
            "nv",
            marks=pytest.mark.skipif(
                not is_nv_available(default_device()), reason="NVALCHEMI is unavailable"
            ),
        ),
    ],
)
def test_search_matches_dense_energy_force_and_virial(method: str) -> None:
    model = _make_model()
    tol = 1e-12 if default_device().type == "cpu" else 1e-10
    # The seeded single-frame input is the first frame of the larger batch.
    expected = _eval(model, "dense", nf=4)
    assert expected[2].abs().max() > 0
    torch.testing.assert_close(_eval(model, method, nf=4), expected, rtol=tol, atol=tol)
    first = tuple(value[:1] for value in expected)
    torch.testing.assert_close(_eval(model, method, nf=1), first, rtol=tol, atol=tol)


@pytest.mark.cuda_ci
@_NV_REQUIRED
def test_nv_single_frame_preserves_periodic_cutoff() -> None:
    """Compacting a padded frame preserves the matrix search at a cutoff tie."""
    from deepmd.execution.geometry.batch import (
        build_batch_graph,
    )
    from deepmd.execution.search import nvalchemi_ragged as ragged
    from deepmd.execution.search.nvalchemi_matrix import (
        build_neighbor_graph_nv,
    )

    model = _make_model()
    # The periodic pair is at the six-unit cutoff. Moving the image shift
    # outside the position difference changes the rounded comparison.
    x = 0.36182640625
    coord = torch.tensor(
        [[[x, 0, 0], [0, 0, 0], [x + 7, 0, 0]]], dtype=torch.float64, device="cuda"
    )
    atype = torch.tensor([[0, -1, 1]], device=coord.device)
    box = torch.eye(3, dtype=coord.dtype, device=coord.device).unsqueeze(0) * 13
    if not ragged.has_ragged_kernels():
        pytest.skip("The native ragged NV decoder is required.")
    ops = torch.ops.deepmd
    with patch.object(
        ops, "ragged_neighbor_edges", wraps=ops.ragged_neighbor_edges
    ) as fill:
        batch = build_batch_graph(model, "nv", coord, atype, box, None)
    fill.assert_called_once()
    expected = build_neighbor_graph_nv(
        coord[:, ::2], atype[:, ::2], box, model.get_rcut()
    )
    assert batch.node_index is not None and batch.node_index.tolist() == [0, 2]
    torch.testing.assert_close(batch.graph.edge_index, expected.edge_index)
    torch.testing.assert_close(batch.graph.edge_mask, expected.edge_mask)
    torch.testing.assert_close(batch.graph.edge_vec, expected.edge_vec, atol=0, rtol=0)
