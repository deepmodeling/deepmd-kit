# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cross-rank ghost exchange of a multi-block DPA4C, on one rank.

Reference = the folded periodic graph, whose edge sources are the owners, so
every source feature is complete by construction. Candidate = the unfolded
LAMMPS layout, owners followed by ghost images with edges for owned
destinations only, completed by one self-send swap that maps every ghost slot
to its owner, through ``border_op`` or through the border plan of a lower that
carries the exchange in its main program. The ghost rows receive no edges, so
without the exchange the second block would read zero moments for every
neighbor across the cell boundary.
"""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_neighbor_graph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.execution.communication import (
    ensure_comm_registered,
)
from deepmd.execution.neighbor.canonical_graph import (
    BorderPlan,
)
from deepmd.export.metadata import (
    Communication,
    communication,
)
from deepmd.model.factory import (
    get_model,
)

from ..export_helpers import (
    trace_model,
)
from .test_export_with_comm import (
    _self_comm_dict,
)

RCUT = 4.0
BOX = 6.0
ATYPE = np.array([[0, 0, 1, 1, 0]], dtype=np.int64)
COORD = np.array(
    [
        [
            [0.3, 3.0, 3.0],
            [5.4, 3.1, 2.8],
            [2.5, 3.0, 3.2],
            [3.6, 4.2, 3.0],
            [1.4, 1.1, 4.7],
        ]
    ],
    dtype=np.float64,
)
CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": [RCUT, 3.5],
        "n_blocks": 2,
        "channels": 16,
        "lmax": 3,
        "n_radial": 8,
        "radial_modes": 2,
        "precision": "float64",
        "seed": 7,
    },
    "fitting_net": {"neuron": [16, 16], "precision": "float64", "seed": 7},
}
ZBL_CONFIG = {
    **CONFIG,
    "type_map": ["O", "He"],
    "bridging_method": "zbl",
    "bridging_clamp": 0.75,
}
THREE_BLOCK_CONFIG = {
    **ZBL_CONFIG,
    "descriptor": {**CONFIG["descriptor"], "rcut": [RCUT, 3.5, 3.5], "n_blocks": 3},
}


def _perturb(model: torch.nn.Module) -> torch.nn.Module:
    """Move every weight off its initialization, the zero maps included."""
    generator = torch.Generator(device="cpu").manual_seed(11)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point():
                noise = torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
                parameter.add_(0.3 * noise.to(parameter.device))
    return model


def _self_border_plan(nloc: int, owners: torch.Tensor) -> BorderPlan:
    """Return the border plan of one self swap that copies every owner to its ghosts."""
    nghost = owners.numel()
    # swap columns: send rank, receive rank, send count, receive count, first
    # receiving row
    return BorderPlan(
        send_nodes=owners,
        swaps=torch.tensor([[0, 0, nghost, nghost, nloc]], dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )


def _run_folded(model: torch.nn.Module, coord: np.ndarray) -> tuple:
    graph = build_neighbor_graph(
        coord, ATYPE, (BOX * np.eye(3)).reshape(1, 3, 3), RCUT, canonicalize=True
    )
    n_node = torch.as_tensor(np.asarray(graph.n_node), dtype=torch.int64)
    folded = NeighborGraph(
        n_node,
        torch.as_tensor(np.asarray(graph.edge_index), dtype=torch.int64),
        torch.as_tensor(np.asarray(graph.edge_vec), dtype=torch.float64),
        torch.as_tensor(np.asarray(graph.edge_mask), dtype=torch.bool),
        n_local=n_node,
    )
    out = model.forward_common_lower_graph(folded, torch.tensor(ATYPE.reshape(-1)))
    energy = out["energy_redu"].detach().numpy().reshape(-1)
    force = -out["energy_derv_r"].detach().numpy().reshape(-1, 3)
    return energy, force


def _run_self_comm(model: torch.nn.Module, coord: np.ndarray, exchange: str) -> tuple:
    nloc = ATYPE.shape[1]
    ext_coord, ext_atype, mapping = extend_coord_with_ghosts(
        coord, ATYPE, (BOX * np.eye(3)).reshape(1, 9), RCUT
    )
    nlist = np.asarray(
        build_neighbor_list(
            ext_coord, ext_atype, nloc, RCUT, [256], distinguish_types=False
        )
    )[0]
    ext_coord = np.asarray(ext_coord).reshape(-1, 3)
    mapping = np.asarray(mapping)[0]
    valid = nlist >= 0
    src = nlist[valid].astype(np.int64)
    dst = np.repeat(np.arange(nloc, dtype=np.int64), nlist.shape[1])[valid.ravel()]
    owners = torch.tensor(mapping[nloc:], dtype=torch.int32, device="cpu")
    comm_dict = (
        _self_border_plan(nloc, owners)
        if exchange == "border_plan"
        else _self_comm_dict(owners, nloc)
    )
    extended = NeighborGraph(
        torch.tensor([ext_coord.shape[0]], dtype=torch.int64),
        torch.tensor(np.stack([src, dst]), dtype=torch.int64),
        torch.tensor(ext_coord[src] - ext_coord[dst], dtype=torch.float64),
        torch.ones(len(src), dtype=torch.bool),
        n_local=torch.tensor([nloc], dtype=torch.int64),
    )
    types = torch.tensor(np.asarray(ext_atype)[0], dtype=torch.int64)
    out = model.forward_common_lower_graph(extended, types, comm_dict=comm_dict)
    energy = out["energy_redu"].detach().numpy().reshape(-1)
    ghost_force = -out["energy_derv_r"].detach().numpy().reshape(-1, 3)
    force = np.zeros((nloc, 3))
    np.add.at(force, mapping, ghost_force)
    return energy, force


@pytest.mark.parametrize(
    ("config", "exchange"),
    [
        (CONFIG, "border_op"),
        (ZBL_CONFIG, "border_plan"),
        (THREE_BLOCK_CONFIG, "border_op"),
        (THREE_BLOCK_CONFIG, "border_plan"),
    ],
    ids=["plain", "bridged", "three_blocks_op", "three_blocks_plan"],
)
def test_exchange_matches_the_folded_graph(config: dict, exchange: str) -> None:
    """Owner-to-ghost updates recover the energy and force of the folded graph."""
    ensure_comm_registered()
    model = _perturb(get_model(copy.deepcopy(config)).to("cpu").eval())
    energy, force = _run_folded(model, COORD)
    exchanged_energy, exchanged_force = _run_self_comm(model, COORD, exchange)
    np.testing.assert_allclose(exchanged_energy, energy, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(exchanged_force, force, rtol=1e-11, atol=1e-11)


def test_identity_exchange_diverges(monkeypatch: pytest.MonkeyPatch) -> None:
    """The folded reference distinguishes stale ghost rows at short range."""
    from deepmd.model.descriptor import dpa4c as module

    ensure_comm_registered()
    model = _perturb(get_model(copy.deepcopy(ZBL_CONFIG)).to("cpu").eval())
    energy, _ = _run_folded(model, COORD)
    monkeypatch.setattr(
        module.DescrptDPA4C,
        "exchange_ghost_rows",
        lambda self, values, comm_dict: values,
    )
    exchanged_energy, _ = _run_self_comm(model, COORD, "border_plan")
    assert np.abs(exchanged_energy - energy).max() > 1e-6


def test_with_comm_export_traces_the_exchange() -> None:
    """A multi-block model freezes a with-comm program that refreshes ghosts."""
    ensure_comm_registered()
    model = _perturb(get_model(copy.deepcopy(ZBL_CONFIG)).to("cpu").eval())
    assert communication(model, "graph") is Communication.SEPARATE
    lower = trace_model(
        {"model": model.serialize()},
        with_comm=True,
        lower_kind="graph",
    )
    assert "deepmd_export.border_op" in str(lower.program.module().code)
