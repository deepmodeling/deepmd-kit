# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    DPA4Functions,
)
from deepmd.dpmodel.neighbor.local.dense import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.exchange.rows import (
    FeatureExchange,
    SingleDomain,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    build_neighbor_list,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.parameters import (
    resample_zero_parameters,
)
from tests.python.execution.graph_inputs.border_plans import (
    self_exchange,
)
from tests.python.execution.graph_inputs.bridging import (
    _bridged_model,
    _dpa4c_model,
)
from tests.support.execution.tracing import (
    trace_graph,
)


@pytest.mark.native_cpu_ci
def test_dpa4_exchange_self_communication() -> None:
    """A self exchange updates four-dimensional ghost features from their owners."""
    block = build(dpa4_model_config()).get_descriptor().blocks[0]
    nlocal, nghost = 4, 3
    n, d, c = nlocal + nghost, 4, 5
    owners = torch.tensor([1, 0, 2], dtype=torch.int32, device="cpu")
    comm = self_exchange(owners, nlocal)
    x = torch.arange(n * d * c, dtype=torch.float64).reshape(n, d, 1, c)
    x.requires_grad_(True)
    x_in = x.detach().clone()
    out, key = block._exchange_features(x, comm)
    assert key is None
    assert out.shape == (n, d, 1, c)
    torch.testing.assert_close(out[:nlocal], x_in[:nlocal])  # owned untouched
    for gi, owner in enumerate(owners):
        torch.testing.assert_close(out[nlocal + gi], x_in[int(owner)])
    (gradient,) = torch.autograd.grad(out.sum(), x)
    expected = torch.zeros_like(x)
    expected[:nlocal] = 1
    expected.index_add_(0, owners, torch.ones_like(x[nlocal:]))
    torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize("heads", [0, 1])
def test_source_adjoint_before_projection(heads: int) -> None:
    """Splitting edge reads across copies must preserve the owner derivative."""
    descriptor = (
        DescrptDPA4(
            ntypes=2,
            channels=8,
            n_radial=8,
            lmax=2,
            n_blocks=2,
            rcut=4.0,
            n_atten_head=heads,
            precision="float32",
            seed=7,
        )
        .cpu()
        .eval()
    )
    resample_zero_parameters(descriptor, seed=4, scale=0.2)
    types = torch.tensor([0, 1, 0, 1]).repeat(2)
    xyz = (
        torch.randn(
            (4, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(4)
        )
        * 0.5
    )
    dst, src = torch.where(~torch.eye(4, dtype=torch.bool))
    vectors = (xyz[src] - xyz[dst]).requires_grad_()
    packets = []
    payloads = []

    class Mirror(SingleDomain):
        def read_rows(self, rows: torch.Tensor) -> torch.Tensor:
            packets.append(("read", rows.dtype, rows.shape))
            payloads.append(rows.detach().clone())
            return rows.clone()

        def add_to_owners(self, copies: torch.Tensor) -> torch.Tensor:
            packets.append(("add", copies.dtype, copies.shape))
            return copies.clone()

    def evaluate(
        indices: torch.Tensor, exchange: FeatureExchange | None, *, checkpoint: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        graph = NeighborGraph(
            n_node=torch.tensor([8]),
            n_local=torch.tensor([4]),
            edge_index=torch.stack((indices, dst)),
            edge_vec=vectors,
            edge_mask=torch.ones_like(src, dtype=torch.bool),
        )
        output = descriptor.call_graph(
            graph,
            types,
            comm_dict=exchange,
            functions=DPA4Functions(checkpoint=checkpoint),
        ).invariant[:4]
        (gradient,) = torch.autograd.grad(output.square().sum(), vectors)
        return output, gradient

    exchange = FeatureExchange(Mirror(), 4, 8)
    expected = evaluate(src, None, checkpoint=False)
    assert expected[1].abs().max() > 0
    actual = evaluate(src + 4 * (dst % 2), exchange, checkpoint=True)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    shape = (4, (9 + heads) * 8)
    schedule = [("read", torch.float32, shape)] * 2 + [
        ("add", torch.float64, shape)
    ] * 2
    assert packets == schedule

    # An input hook changes this receiver's computation, never the source
    # features supplied to a peer evaluating the unmodified model.
    conv = descriptor.blocks[-1].so2_conv
    with conv.register_forward_pre_hook(
        lambda module, args: (args[0] * 0.5, *args[1:])
    ):
        reference = evaluate(src, None, checkpoint=False)
        observed = evaluate(src, exchange, checkpoint=False)
    assert not torch.equal(reference[0], expected[0])
    torch.testing.assert_close(observed, reference, rtol=1e-12, atol=1e-12)
    assert packets == schedule * 2
    torch.testing.assert_close(payloads[3], payloads[1], rtol=0, atol=0)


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


@pytest.mark.native_cpu_ci
@pytest.mark.parametrize("gap", [0.4, 1.9], ids=["frozen", "transition"])
def test_bridged_exchange(gap: float) -> None:
    """A cross-boundary pair samples both parts of the contact clamp."""
    model = _bridged_model()
    folded, images, owner = _graphs(_contact(gap))
    reference = folded.evaluate(model, {}, do_atomic_virial=True)
    send = owner[4:].int()
    comm = self_exchange(send, 4)
    _check_outputs(
        reference,
        images.evaluate(model, {}, comm_dict=comm, do_atomic_virial=True),
        owner,
    )
    stale = images.evaluate(model, {})
    assert (stale["energy"] - reference["energy"]).abs().max() > 1e-6


@pytest.mark.native_cpu_ci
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
        plan = self_exchange(owner[4:].int(), 4)
        _check_outputs(
            reference,
            images.evaluate(model, {}, comm_dict=plan, do_atomic_virial=True),
            owner,
        )
        graph = attach_edge_csr(images.graph, len(owner), canonicalize=True)
        inputs = images._replace(graph=graph)
        if traced is None:
            traced = trace_graph(model, inputs, do_atomic_virial=True, border=plan)
        result = traced(
            *inputs.tensor_args(), plan.send_nodes, plan.swaps, plan.communicator
        )
        _check_outputs(reference, result, owner)


@pytest.mark.native_cpu_ci
@pytest.mark.parametrize(
    ("bridged", "blocks"),
    [(False, 2), (True, 2), (True, 3)],
    ids=["plain", "bridged", "three_blocks"],
)
def test_dpa4c_exchange(bridged: bool, blocks: int) -> None:
    model = _dpa4c_model(bridged=bridged, blocks=blocks)
    coord = np.array(
        [[[0.3, 3, 3], [5.4, 3.1, 2.8], [2.5, 3, 3.2], [3.6, 4.2, 3], [1.4, 1.1, 4.7]]]
    )
    folded, images, owner = _graphs(coord)
    reference = folded.evaluate(model, {}, do_atomic_virial=True)
    send = owner[5:].int()
    comm = self_exchange(send, 5)
    _check_outputs(
        reference,
        images.evaluate(model, {}, comm_dict=comm, do_atomic_virial=True),
        owner,
        force_tolerance=1e-11,
    )
    if bridged and blocks == 2:
        stale = images.evaluate(model, {})
        assert (stale["energy"] - reference["energy"]).abs().max() > 1e-6
