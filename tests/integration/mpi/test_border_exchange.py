# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiate physical-frame operations with an MPI client."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import pytest
import torch
import torch.distributed as dist

from deepmd.execution.exchange import (
    add_to_owners,
    frame_sum,
    read_rows,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from mpi4py import (
        MPI,
    )

pytestmark = pytest.mark.mpi


@pytest.fixture
def partition() -> Iterator[MPI.Comm]:
    """Reverse the rank order so that using the world group gives wrong rows."""
    mpi = pytest.importorskip("mpi4py.MPI")
    world = mpi.COMM_WORLD
    if world.size < 4:
        pytest.skip("requires four MPI ranks")
    group = world.Split(0, -world.rank)
    try:
        yield group
    finally:
        group.Free()


class _Route:
    """Relay rows to the next rank in rounds, then select the requested rows."""

    def __init__(
        self,
        group: MPI.Comm,
        owned: int,
        rounds: Sequence[tuple[Sequence[int], int]],
        reads: Sequence[int],
        device: torch.device,
        *,
        nccl: bool = False,
    ) -> None:
        self.group = group
        self.nccl = nccl
        self.order: list[str] = []
        self.rows = owned
        valid = True
        for indices, count in rounds:
            valid &= count >= 0 and all(0 <= i < self.rows for i in indices)
            self.rows += count
        valid &= all(0 <= i < self.rows for i in reads)
        # No rank enters the first send until the whole schedule matches.
        sends = tuple(len(indices) for indices, _ in rounds)
        receives = tuple(count for _, count in rounds)
        peers = group.allgather((valid, sends, receives))
        for rank, (ok, _, incoming) in enumerate(peers):
            if not ok or peers[rank - 1][1] != incoming:
                raise ValueError(f"Invalid route on rank {rank}")
        self.rounds = [
            (torch.tensor(indices, dtype=torch.long, device=device), count)
            for indices, count in rounds
        ]
        self.reads = torch.tensor(reads, dtype=torch.long, device=device)

    def _send(self, rows: torch.Tensor, count: int, direction: int) -> torch.Tensor:
        rank, size = self.group.rank, self.group.size
        dest, source = (rank + direction) % size, (rank - direction) % size
        if self.nccl:
            received = rows.new_empty(count, rows.size(1))
            sent, incoming = [0] * size, [0] * size
            sent[dest], incoming[source] = len(rows), count
            dist.all_to_all_single(received, rows, incoming, sent)
            return received
        received = rows.new_empty((count, rows.size(1)), device="cpu")
        self.group.Sendrecv(
            rows.cpu().numpy(), dest, recvbuf=received.numpy(), source=source
        )
        return received.to(rows.device)

    def read_rows(self, owned: torch.Tensor) -> torch.Tensor:
        self.order.append("read")
        rows = owned
        for indices, count in self.rounds:
            received = self._send(rows.index_select(0, indices), count, 1)
            rows = torch.cat((rows, received))
        return rows.index_select(0, self.reads)

    def add_to_owners(self, contributions: torch.Tensor) -> torch.Tensor:
        self.order.append("add")
        rows = contributions.new_zeros(self.rows, contributions.size(1))
        rows.index_add_(0, self.reads, contributions)
        for indices, count in reversed(self.rounds):
            prefix = len(rows) - count
            received = self._send(rows[prefix:], len(indices), -1)
            rows = rows[:prefix]
            rows.index_add_(0, indices, received)
        return rows

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        self.order.append("sum")
        if self.nccl:
            whole = share.clone()
            dist.all_reduce(whole)
            return whole
        whole = share.new_empty(share.shape, device="cpu")
        self.group.Allreduce(share.cpu().contiguous().numpy(), whole.numpy())
        return whole.to(share.device)


@pytest.mark.parametrize(
    "transport",
    [
        pytest.param("cpu", marks=pytest.mark.mpi_cpu),
        pytest.param("cuda", marks=pytest.mark.mpi_cuda),
        pytest.param("nccl", marks=pytest.mark.mpi_cuda),
    ],
)
def test_relay_and_repeated_images(
    partition: MPI.Comm, transport: str, tmp_path: Path
) -> None:
    """Relay wide features through a ghost-only rank with a fourth rank empty."""
    device = torch.device("cpu")
    if transport != "cpu":
        from mpi4py import (
            MPI,
        )

        local = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
        available = torch.cuda.device_count() >= local.size
        device = torch.device("cuda", local.rank)
        local.Free()
        if not partition.allreduce(available, op=MPI.LAND):
            pytest.skip("requires one GPU per local rank")
        torch.cuda.set_device(device)

    rank = partition.rank
    count = 256
    route = _Route(
        partition,
        count if rank == 0 else 0,
        [
            (range(count) if rank == i else (), count if rank == i + 1 else 0)
            for i in range(2)
        ],
        [*range(count), 0] if rank == 2 else [],
        device,
        nccl=transport == "nccl",
    )
    # A packet exceeds 512 KiB. Two images of row zero contribute +2 and -5
    # to an owner that already holds +7 in the final force accumulation.
    payload = torch.arange(count * 513, dtype=torch.float32, device=device).view(
        count, -1
    )
    images = torch.cat((payload, payload[:1]))
    adjoint = images + 1
    adjoint[0] = 2
    adjoint[-1] = -5
    owner_sum = adjoint[:-1].clone()
    owner_sum[0] = -3
    rows = payload[: count if rank == 0 else 0].clone().requires_grad_()
    upstream = adjoint[: len(images) if rank == 2 else 0].clone().requires_grad_()
    force = rows.new_full((len(rows), 3), 7, dtype=torch.float64)
    force[1:] = 2**-31

    def evaluate() -> tuple[torch.Tensor, ...]:
        result = read_rows(rows, route)
        (gradient,) = torch.autograd.grad(result, rows, upstream, create_graph=True)
        (projected,) = torch.autograd.grad(gradient, upstream, rows)
        folded = force + add_to_owners(upstream[:, :3].double(), route)
        return result, gradient, projected, folded, frame_sum(rows[:, 0].sum(), route)

    def check(outputs: tuple[torch.Tensor, ...], scale: int) -> None:
        result, gradient, projected, folded, whole = outputs
        expected = images[: len(upstream)] * scale
        partial = owner_sum[: len(rows)] * scale
        for actual, reference in (
            (result, expected),
            (gradient, partial),
            (projected, expected),
            (folded, force + partial[:, :3].double()),
            (whole, payload[:, 0].sum() * scale),
        ):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    if transport != "nccl":
        outputs = evaluate()
        assert (
            partition.allgather(route.order)
            == [["read", "add", "read", "add", "sum"]] * partition.size
        )
        check(outputs, 1)
        return

    store = partition.bcast((tmp_path / "store").as_uri(), root=0)
    dist.init_process_group(
        "nccl",
        init_method=store,
        rank=rank,
        world_size=partition.size,
        device_id=device,
    )
    try:
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            check(evaluate(), 1)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            outputs = evaluate()
        for scale in (2, 1):
            rows.detach().copy_(payload[: len(rows)] * scale)
            upstream.detach().copy_(adjoint[: len(upstream)] * scale)
            graph.replay()
            check(outputs, scale)
        graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.mpi_cpu
def test_feature_pullback_after_migration(partition: MPI.Comm) -> None:
    """Check E = (x_C - x_B) (x_B - x_A) through two separate reads."""
    rank = partition.rank
    position = torch.empty(1, 1, dtype=torch.float64)
    results = []
    # C, B and A move by one domain. B and A replace prior owners at the
    # same address and length, while one domain empties and another fills.
    for offset in (0, 1, 0):
        atom = rank - offset
        owned = int(0 <= atom < 3)
        send = [0] if atom in (0, 1) else []
        receive = int(atom in (1, 2))
        route = _Route(
            partition, owned, [(send, receive)], [1] if receive else [], position.device
        )
        if owned:
            position.fill_((3, 1, 0)[atom])
        x = position[:owned].requires_grad_()
        delta = read_rows(x, route) - x[:receive]
        h = torch.cat((delta, x[receive:] * 0))
        share = (read_rows(h, route) * delta).sum()
        energy = frame_sum(share, route)
        # Seed only one copy, including when that domain owns no atoms.
        (dx,) = torch.autograd.grad(energy, x, energy.new_tensor(float(rank == 0)))
        results.append(
            partition.allgather((energy.item(), (-dx).flatten().tolist(), route.order))
        )

    for step in results:
        assert all(
            e == 2 and order == ["read", "read", "sum", "sum", "add", "add"]
            for e, _, order in step
        )
        torch.testing.assert_close(
            position.new_tensor([v for _, force, _ in step for v in force]),
            position.new_tensor([-1, -1, 2]),
            rtol=0,
            atol=0,
        )


@pytest.mark.mpi_cpu
def test_open_charge_sources(partition: MPI.Comm) -> None:
    """A remote excluded site still changes the constrained charges of both ends."""
    import math

    import numpy as np

    from deepmd import (
        execution,
    )
    from deepmd.dpmodel.long_range import (
        COULOMB_CONSTANT,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.structures import (
        AtomicFrames,
    )

    from ...cases.models.long_range import (
        _config,
    )
    from ...python.support.long_range import (
        _set_constant_charges,
    )

    config = _config("les")
    config["pair_exclude_types"] = [[0, 1]]
    model = get_model(config).cpu().eval()
    _set_constant_charges(model.atomic_model, np.array([[1.0], [-1.0]]))
    bias = model.atomic_model.long_range.charge_net.bias_atom_e.requires_grad_()
    request = execution.Request(
        outputs=("energy", "atom_energy", "force", "virial"),
        parameter_gradients=("atom_energy",),
    )
    evaluate = execution.bind(model, request, execution.Target(bias.device, "domain"))
    # Neutrality changes (1, 1, -1) to (2/3, 2/3, -4/3). Only the first
    # pair interacts. Both endpoints are outside the short-range cutoff.
    r = 5.0
    a = config["long_range"]["kernel"]["alpha"]
    coupling = COULOMB_CONSTANT * (4 / 9)
    energy = coupling * math.erf(a * r) / r
    derivative = 2 * a * math.exp(-((a * r) ** 2)) / math.sqrt(math.pi)
    slope = (coupling * derivative - energy) / r
    x = bias.new_zeros((3, 3))
    x[:, 0] = bias.new_tensor([0.0, r, 2 * r])
    types = torch.tensor([0, 0, 1])
    forces = torch.zeros_like(x)
    forces[:, 0] = bias.new_tensor([slope, -slope, 0.0])
    rank = partition.rank
    for owners in ((0, 1, 2), (2, 0, 1), (1, 1, 3)):
        atoms = [i for i, owner in enumerate(owners) if owner == rank]
        count = len(atoms)
        total = count
        send = range(count)
        rounds = []
        for step in range(1, partition.size):
            receive = owners.count((rank - step) % partition.size)
            rounds.append((send, receive))
            send = range(total, total + receive)
            total += receive
        route = _Route(partition, count, [], [], x.device)
        route.remote = _Route(partition, count, rounds, range(count, total), x.device)
        out = evaluate(
            AtomicFrames(x[None, atoms], types[None, atoms]),
            offsets=types.new_zeros(count + 1),
            source=types[:0],
            image_shifts=types.new_empty((0, 3)),
            partition=route,
        )
        # Unequal upstream weights also test the remote source pullback.
        weight = bias.new_tensor([2.0, 5.0, 11.0])[atoms]
        (gradient,) = torch.autograd.grad((out["atom_energy"] * weight).sum(), bias)
        gradient = partition.allreduce(gradient)
        torch.testing.assert_close(
            gradient[:, 0], bias.new_tensor([3.5, -3.5]) * energy
        )
        torch.testing.assert_close(out["energy"], bias.new_tensor([energy]))
        torch.testing.assert_close(
            out["atom_energy"], bias.new_tensor([[0.5, 0.5, 0]])[:, atoms] * energy
        )
        torch.testing.assert_close(out["force"], forces[None, atoms])
        torch.testing.assert_close(out["virial"], (forces.T @ x)[None])


@pytest.mark.mpi_cpu
def test_reject_inconsistent_rounds_before_transfer(partition: MPI.Comm) -> None:
    """A bad sender or a short packet must not strand a peer in a transfer."""
    rank = partition.rank
    for invalid in ([1], []):
        with pytest.raises(ValueError, match="Invalid route"):
            _Route(
                partition,
                1,
                [(invalid if rank == 1 else [0], 1)],
                [1],
                torch.device("cpu"),
            )

    # The valid retry includes a local read and two images of the same row.
    route = _Route(partition, 1, [([0], 1)], [0, 1, 1], torch.device("cpu"))
    x = torch.tensor([[float(rank)]], requires_grad=True)
    count = frame_sum(torch.tensor(len(x)), route)
    centered = x - frame_sum(x.sum(), route) / count
    y = read_rows(centered, route)
    (dx,) = torch.autograd.grad(rank * y.sum(), x)
    size = partition.size
    mean = (size - 1) / 2
    previous = (rank - 1) % size
    following = (rank + 1) % size
    assert count.item() == size
    torch.testing.assert_close(y, x.new_tensor([[rank], [previous], [previous]]) - mean)
    # Each rank consumes one local row and reads its predecessor twice.
    expected = rank + 2 * following - 3 * mean
    torch.testing.assert_close(dx, x.new_tensor([[expected]]))


@pytest.mark.mpi_cpu
@pytest.mark.parametrize("virtual", [False, True], ids=["native", "virtual"])
def test_multilayer_force_training_after_migration(
    partition: MPI.Comm, virtual: bool
) -> None:
    """Return intermediate and endpoint derivatives across two empty relays."""
    from deepmd import (
        execution,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.structures import (
        AtomicFrames,
    )

    from ...cases.models.bridging import (
        ZBL_CONFIG,
    )
    from ...cases.models.virtual_spin import (
        SPIN_DPA3_DATA,
    )

    config = (
        SPIN_DPA3_DATA
        if virtual
        else {
            **ZBL_CONFIG,
            "spin": {"use_spin": [True, False], "scheme": "native:exchange"},
        }
    )
    model = get_model(config).eval()
    device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(2024)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        for parameter in parameters:
            if not torch.count_nonzero(parameter):
                parameter.normal_(std=0.05, generator=generator)

    positions = torch.tensor(
        [[0, 0, 0], [1.55, 0, 0], [4.2, 0.4, 0], [5.7, 0, 0.3]], dtype=torch.float64
    )
    types = torch.tensor([0, 1, 0, 1])
    moments = positions.new_tensor([[1, 0, 0.3], [0, 0, 0], [0, -0.8, 0], [0, 0, 0.7]])

    def frame(atoms: list[int]) -> AtomicFrames:
        return AtomicFrames(
            positions[atoms],
            types[atoms],
            conditions={"spin": moments[atoms]},
        )

    def force_gradient(force: torch.Tensor) -> torch.Tensor:
        gradients = torch.autograd.grad(
            force.square().sum(), parameters, allow_unused=True
        )
        return torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for g, p in zip(gradients, parameters, strict=True)
            ]
        )

    request = execution.Request(
        outputs=(
            "energy",
            "force",
            "force_mag",
            "virial",
            "atom_energy",
            "atom_virial",
        ),
        parameter_gradients=("force",),
    )
    whole = execution.bind(model, request, execution.Target(device))
    evaluate = execution.bind(model, request, execution.Target(device, "domain"))
    reference = whole(frame([0, 1, 2, 3]))
    gradient = force_gradient(reference["force"])
    assert gradient.abs().max() > 1e-5

    for shift, order in ((0, [0, 1, 2, 3]), (0, [2, 1, 0, 3]), (1, [0, 1, 2, 3])):
        rank = (partition.rank - shift) % partition.size
        # The first two ranks own two atoms each. The second rank returns
        # its rows to the first via every intervening empty rank.
        atoms = (order if rank == 0 else order[2:] + order[:2]) if rank < 2 else []
        owned = atoms[:2]
        rounds = [
            (
                range(2) if rank == i else (),
                2 if rank == (i + 1) % partition.size else 0,
            )
            for i in range(partition.size)
        ]
        route = _Route(partition, len(owned), rounds, range(2, len(atoms)), device)
        # Every owned center receives all other positions. The network's
        # cutoff leaves end atoms interacting only through the middle pair.
        source = [j for i in range(len(owned)) for j in range(len(atoms)) if i != j]
        actual = evaluate(
            frame(atoms),
            offsets=3 * torch.arange(len(owned) + 1),
            source=torch.tensor(source, dtype=torch.int64),
            image_shifts=torch.zeros(len(source), 3, dtype=torch.int64),
            stable_ids=torch.tensor(atoms, dtype=torch.int64) if virtual else None,
            partition=route,
        )
        summed = partition.allreduce(force_gradient(actual["force"]))
        torch.testing.assert_close(summed, gradient, rtol=1e-10, atol=1e-10)
        for name, value in actual.items():
            expected = reference[name]
            if reference.specs[name].row_axis is not None:
                expected = expected[:, owned]
                assert torch.equal(actual.valid(name), reference.valid(name)[:, owned])
            torch.testing.assert_close(value, expected, rtol=1e-10, atol=1e-10)
