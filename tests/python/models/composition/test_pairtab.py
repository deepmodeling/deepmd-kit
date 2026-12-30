# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the tabulated pair interaction against a Lennard-Jones potential."""

from pathlib import (
    Path,
)

import numpy as np
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
    save_dp_model,
)
from deepmd.execution.bindings.atomic_model import (
    PairTabAtomicModel,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)


def test_three_type_pairs() -> None:
    """Both ends of each dimer receive half its energy at the last input knot."""
    model = PairTabAtomicModel(
        tab_file=SYNTHETIC_THREE_TYPE_TABLE, rcut=4.0, sel=1, type_map=["O", "H", "B"]
    ).to(DEVICE)
    types = torch.triu_indices(3, 3, device=DEVICE).T.contiguous()
    coord = torch.zeros((6, 2, 3), dtype=torch.float64, device=DEVICE)
    coord[:, 1, 0] = 1.0
    graph = build_bounded_graph(
        coord, types, None, model.get_rcut(), model.get_nnei(), edge_dtype=coord.dtype
    )
    energies = model(graph, types.flatten())["energy"].reshape(6, 2)
    reference = torch.arange(1, 7, dtype=coord.dtype, device=DEVICE) * 0.5
    torch.testing.assert_close(
        energies, reference[:, None].expand(-1, 2), atol=1e-12, rtol=0
    )


def test_pairtab_lennard_jones(tmp_path: Path) -> None:
    """Distinct well depths identify both like pairs and the mixed pair."""
    table = tmp_path / "lj.txt"
    r = np.linspace(1.1, 2.0, 9001)
    v = 4 * (r**-12 - r**-6)
    np.savetxt(table, np.column_stack((r, v, 2 * v, 3 * v)))
    model = PairTabAtomicModel(
        tab_file=str(table), rcut=2.0, sel=4, type_map=["A", "B"]
    ).to(DEVICE)

    # Each pair contributes once at each endpoint. The last slot is vacant.
    positions = torch.tensor(
        [[0, 0, 0], [1.23456, 0, 0], [0, 1.37453, 0], [1.30302, 1.30781, 0]],
        dtype=torch.float64,
        device=DEVICE,
    )
    types = torch.tensor([[0, 1, 0, 1]], device=DEVICE)

    def pair_energy(model: PairTabAtomicModel) -> torch.Tensor:
        graph = build_bounded_graph(
            positions[None],
            types,
            None,
            model.get_rcut(),
            model.get_nnei(),
            edge_dtype=positions.dtype,
        )
        return model(graph, types.flatten())["energy"].sum()

    before = positions.clone()
    energy = pair_energy(model)
    assert not positions.requires_grad
    torch.testing.assert_close(positions, before)

    # Sum each unordered pair once in the analytic reference.
    positions.requires_grad_()
    i, j = torch.triu_indices(4, 4, offset=1, device=DEVICE)
    epsilon = 1 + types[0, i] + types[0, j]
    distance = torch.linalg.vector_norm(positions[i] - positions[j], dim=1)
    expected = (4 * epsilon * (distance**-12 - distance**-6)).sum()
    actual = pair_energy(model)
    for value in (energy, actual):
        torch.testing.assert_close(value, expected, atol=1e-10, rtol=0)
    (grad,) = torch.autograd.grad(actual, positions)
    (reference,) = torch.autograd.grad(expected, positions)
    torch.testing.assert_close(grad, reference, atol=1e-9, rtol=0)

    # A checkpoint can supply different coefficients from the source file.
    state = model.state_dict()
    state["tab_data"] = 2 * state["tab_data"]
    model.load_state_dict(state)
    restored = PairTabAtomicModel.deserialize(model.serialize()).to(DEVICE)
    torch.testing.assert_close(pair_energy(restored), 2 * expected, atol=2e-10, rtol=0)

    # A single-precision coefficient buffer must remain portable through HDF5.
    path = str(tmp_path / "pair.dp")
    restored.float()
    save_dp_model(path, {"model": restored.serialize()})
    portable = PairTabAtomicModel.deserialize(load_dp_model(path)["model"]).to(DEVICE)
    torch.testing.assert_close(portable.tab_data, restored.tab_data, rtol=0, atol=0)
    torch.testing.assert_close(portable.tab_info, restored.tab_info, rtol=0, atol=0)
