# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare periodic owner graphs with forward and reverse halo exchange.

The explicit image layout has edges only for owned centers. Ghost features
therefore need updating between blocks, and image forces must return to their
owners. The folded periodic graph needs neither operation.
"""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
    build_neighbor_graph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.runtime.communication import (
    BorderPlan,
)
from deepmd.export.graph import (
    trace_graph,
)
from deepmd.export.inputs import (
    graph_inputs,
)

from ....cases.data.exchange import (
    _self_comm_dict,
)
from ...support.bridged import (
    _bridged_model,
    _dpa4c_model,
)

_BOX = np.eye(3).reshape(1, 3, 3) * 6.0
_RCUT = 4.0


def _graphs(
    coord: np.ndarray, spin: torch.Tensor | None = None
) -> tuple[GraphInputs, GraphInputs, torch.Tensor]:
    """Build both neighborhoods independently from the same physical frame."""
    nloc = coord.shape[1]
    atype = np.array([[0, 0, 1, 1, 0][:nloc]], dtype=np.int64)
    folded = build_neighbor_graph(
        torch.as_tensor(coord),
        torch.as_tensor(atype),
        torch.as_tensor(_BOX),
        _RCUT,
        canonicalize=True,
    )
    reference = GraphInputs.from_graph(
        folded, torch.as_tensor(atype[0]), n_local=folded.n_node, spin=spin
    )

    positions, types, mapping = extend_coord_with_ghosts(
        coord, atype, _BOX.reshape(1, 9), _RCUT
    )
    # The dense list supplies every edge into an owned center, without a quota.
    neighbors = build_neighbor_list(
        positions, types, nloc, _RCUT, [256], distinguish_types=False
    )[0]
    dst, slots = np.nonzero(neighbors >= 0)
    src = neighbors[dst, slots]
    xyz = positions.reshape(-1, 3)
    graph = NeighborGraph(
        n_node=torch.tensor([len(xyz)]),
        edge_index=torch.tensor(np.stack((src, dst)), dtype=torch.int64),
        edge_vec=torch.tensor(xyz[src] - xyz[dst]),
        edge_mask=torch.ones(len(src), dtype=torch.bool),
        n_local=torch.tensor([nloc]),
    )
    owner = torch.as_tensor(mapping[0], dtype=torch.int64)
    images = GraphInputs(
        graph,
        torch.as_tensor(types[0], dtype=torch.int64),
        spin=None if spin is None else spin[owner],
    )
    return reference, images, owner


def _border_plan(owners: torch.Tensor, nloc: int) -> BorderPlan:
    """Send the owner of each ghost back to the same rank in one swap."""
    count = owners.numel()
    return BorderPlan(
        send_nodes=owners,
        swaps=torch.tensor([[0, 0, count, count, nloc]], dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )


def _check_outputs(
    reference: dict[str, torch.Tensor],
    actual: dict[str, torch.Tensor],
    owner: torch.Tensor,
    *,
    force_tolerance: float = 1e-12,
) -> None:
    torch.testing.assert_close(
        actual["energy"], reference["energy"], rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        actual["virial"],
        reference["virial"],
        rtol=force_tolerance,
        atol=force_tolerance,
    )
    owned = reference["atom_energy"].shape[0]
    for key in ("atom_energy", "mask"):
        torch.testing.assert_close(
            actual[key][:owned], reference[key], rtol=1e-12, atol=1e-12
        )
        assert not actual[key][owned:].any()
    for key in ("force", "force_mag", "atom_virial"):
        if key == "force_mag" and key not in reference:
            continue
        expected = reference[key]
        folded = torch.zeros_like(expected).index_add_(0, owner, actual[key])
        torch.testing.assert_close(
            folded, expected, rtol=force_tolerance, atol=force_tolerance
        )


def _contact(gap: float) -> np.ndarray:
    # The Ni pair spans the periodic boundary. The O pair is inside the cell.
    half = gap / 2
    return np.array([[[half, 3, 3], [6 - half, 3, 3], [2.5, 3, 3], [3.6, 3.2, 3]]])


@pytest.mark.parametrize("gap", [0.4, 1.9], ids=["frozen", "transition"])
def test_bridged_exchange(gap: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cross-boundary pair samples both parts of the contact clamp."""
    from deepmd.execution.descriptors.dpa4_nn import (
        block,
    )

    model = _bridged_model()
    folded, images, owner = _graphs(_contact(gap))
    reference = folded.evaluate(model, {}, do_atomic_virial=True)
    # The host table borrows the owner buffer for both exchange directions.
    send = owner[4:].int()
    comm = _self_comm_dict(send, 4)
    _check_outputs(
        reference,
        images.evaluate(model, {}, comm_dict=comm, do_atomic_virial=True),
        owner,
    )
    monkeypatch.setattr(block, "exchange_graph_rows", lambda rows, comm_dict: rows)
    stale = images.evaluate(model, {}, comm_dict=comm)
    assert (stale["energy"] - reference["energy"]).abs().max() > 1e-6


def test_bridged_spin_exchange() -> None:
    """The same traced exchange handles both contact regimes and magnetic forces."""
    model = _bridged_model(spin=True)
    spin = torch.tensor(np.random.default_rng(11).normal(size=(4, 3)))
    spin = spin / spin.norm(dim=-1, keepdim=True)
    traced = None
    for gap in (0.4, 1.9):
        folded, images, owner = _graphs(_contact(gap), spin)
        reference = folded.evaluate(model, {}, do_atomic_virial=True)
        assert reference["force_mag"].abs().max() > 0
        plan = _border_plan(owner[4:].int(), 4)
        _check_outputs(
            reference,
            images.evaluate(model, {}, comm_dict=plan, do_atomic_virial=True),
            owner,
        )
        graph = attach_edge_csr(images.graph, len(owner), canonicalize=True)
        inputs = graph_inputs(
            images._replace(graph=graph),
            border={
                "communicator": plan.communicator,
                "halo_send": plan.send_nodes,
                "halo_swaps": plan.swaps,
            },
        )
        if traced is None:
            traced = trace_graph(model, inputs, do_atomic_virial=True)
        _check_outputs(reference, traced(*inputs.args), owner)


@pytest.mark.parametrize(
    ("bridged", "blocks", "plan"),
    [(False, 2, False), (True, 2, True), (True, 3, False), (True, 3, True)],
    ids=["plain", "bridged", "three_blocks_op", "three_blocks_plan"],
)
def test_dpa4c_exchange(
    bridged: bool, blocks: int, plan: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepmd.execution.descriptors.dpa4c import (
        DescrptDPA4C,
    )

    model = _dpa4c_model(bridged=bridged, blocks=blocks)
    coord = np.array(
        [[[0.3, 3, 3], [5.4, 3.1, 2.8], [2.5, 3, 3.2], [3.6, 4.2, 3], [1.4, 1.1, 4.7]]]
    )
    folded, images, owner = _graphs(coord)
    reference = folded.evaluate(model, {}, do_atomic_virial=True)
    send = owner[5:].int()
    comm = _border_plan(send, 5) if plan else _self_comm_dict(send, 5)
    _check_outputs(
        reference,
        images.evaluate(model, {}, comm_dict=comm, do_atomic_virial=True),
        owner,
        force_tolerance=1e-11,
    )
    if bridged and blocks == 2:
        monkeypatch.setattr(
            DescrptDPA4C, "exchange_ghost_rows", lambda self, values, comm_dict: values
        )
        stale = images.evaluate(model, {}, comm_dict=comm)
        assert (stale["energy"] - reference["energy"]).abs().max() > 1e-6
