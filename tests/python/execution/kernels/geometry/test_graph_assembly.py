# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native assembly of directed edge gradients into node and frame outputs."""

import pytest
import torch

from deepmd.execution.geometry.csr import (
    build_edge_csr,
)
from deepmd.execution.kernels.graph.force_virial import (
    canonical_edge_force_virial,
    edge_force_virial,
    op_available,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.execution.response.edges import edge_force_virial as scatter
from deepmd.execution.runtime.target import (
    backend_device_type,
)
from deepmd.tensors.device import (
    default_device,
)

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.skipif(
        not op_available(), reason="Requires native force and virial assembly"
    ),
]


@pytest.mark.native_ci
def test_masked_ragged_assembly() -> None:
    """Interior masks affect both endpoints and the source magnetic reduction."""
    # Nine virial components per frame exceed the CUDA grid-y limit. In each
    # frame, every node receives a self image and an edge from its predecessor.
    sizes = [1, 4, 2, 7] * 2048
    counts = torch.tensor(sizes, device=default_device())
    total = sum(sizes)
    nodes = torch.arange(total, device=default_device())
    end = counts.cumsum(0)
    previous = nodes - 1
    previous[end - counts] = end - 1
    source = torch.cat((nodes, previous))
    index = torch.stack((source, nodes.repeat(2)))
    generator = torch.Generator(device=default_device()).manual_seed(31)
    mask = torch.rand(len(source), generator=generator, device=default_device()) > 0.2
    gradient, vectors, spin = torch.randn(
        3,
        len(source),
        3,
        generator=generator,
        device=default_device(),
        dtype=torch.float64,
    )
    # Build the topology before masking so invalid edges remain inside CSR rows.
    *_, dst_order, dst_rows, src_order, src_rows = build_edge_csr(
        index, vectors, torch.ones_like(mask), total
    )
    args = (
        gradient,
        vectors,
        index,
        mask,
        dst_order,
        dst_rows,
        src_order,
        src_rows,
        counts,
    )
    force, atomic, frame, magnetic = edge_force_virial(*args, spin, total, True)
    expected = scatter(gradient, vectors, index, mask, counts, node_capacity=total)
    torch.testing.assert_close((force, atomic, frame), expected, atol=1e-12, rtol=1e-12)
    reference = spin.new_zeros(total, 3).index_add(0, source[mask], spin[mask])
    torch.testing.assert_close(magnetic, reference, atol=1e-12, rtol=1e-12)

    plain, absent, virial, no_spin = edge_force_virial(
        *args, spin.new_empty(0), total, False
    )
    assert absent.shape == (0, 3, 3)
    assert no_spin.shape == (0,)
    torch.testing.assert_close((plain, virial), (force, frame), atol=0, rtol=0)


@pytest.mark.native_ci
def test_spin_gradient_on_empty_edges() -> None:
    """A rank-two empty cotangent still produces one magnetic force per node."""
    counts = torch.tensor([2], device=default_device())
    rows = counts.new_zeros(3)
    order = counts.new_empty(0)
    vectors = torch.empty(0, 3, device=default_device(), dtype=torch.float64)
    *_, magnetic = edge_force_virial(
        vectors,
        vectors,
        order.view(2, 0),
        order.bool(),
        order,
        rows,
        order,
        rows,
        counts,
        vectors,
        2,
        True,
    )
    torch.testing.assert_close(magnetic, vectors.new_zeros(2, 3))

    # An empty node axis still has a typed gradient and source permutation.
    for grad, permutation, field in (
        (vectors.long(), order, "edge_gradient"),
        (vectors, order.float(), "source_order"),
    ):
        with pytest.raises(RuntimeError, match=field):
            canonical_edge_force_virial(
                grad, grad, rows[:1], rows[:1], permutation, rows[:1], grad, 0, True
            )


@pytest.mark.native_ci
def test_compact_assembly_ignores_guards() -> None:
    """A compact graph excludes the storage suffix using its row pointers alone."""
    index = torch.tensor(
        [[2, 0, 0, 2, 0, 0, 0], [0, 0, 1, 2, 2, 0, 0]], device=default_device()
    )
    counts = torch.tensor([3], device=default_device())
    positions = torch.arange(7, device=default_device())
    mask = positions < 5
    dst_order, dst_rows, src_order, src_rows = torch.ops.deepmd.build_graph_csr(
        index, 3, 5
    )
    torch.testing.assert_close(dst_order, positions)
    torch.testing.assert_close(dst_rows, counts.new_tensor([0, 2, 3, 5]))
    torch.testing.assert_close(src_rows, counts.new_tensor([0, 3, 3, 5]))
    torch.testing.assert_close(
        index[0, src_order[:5]], counts.new_tensor([0, 0, 0, 2, 2])
    )
    torch.testing.assert_close(src_order[5:], positions[5:])

    generator = torch.Generator(device=default_device()).manual_seed(7)
    gradient, vectors = torch.randn(
        2, 7, 3, generator=generator, device=default_device(), dtype=torch.float32
    )
    # The x derivative of a periodic self image exceeds the precision
    # available for forces from other atoms. Its virial remains observable.
    gradient[:, 0] = gradient.new_tensor([0.5, 0, 0, 2**27, -0.5, 0, 0])
    no_spin = vectors.new_empty(0)
    compact = (
        gradient,
        vectors,
        dst_rows,
        src_rows,
        src_order,
        counts,
        no_spin,
        3,
        True,
    )
    generic = edge_force_virial(
        gradient,
        vectors,
        index,
        mask,
        dst_order[:0],
        dst_rows,
        src_order,
        src_rows,
        counts,
        no_spin,
        3,
        True,
    )
    expected = scatter(gradient, vectors, index, mask, counts, node_capacity=3)
    for actual in (
        canonical_edge_force_virial(*compact),
        canonical_edge_force_virial(*compact, source=index[0]),
        generic,
    ):
        assert actual[0][:, 0].tolist() == [1.0, 0.0, -1.0]
        torch.testing.assert_close(actual[:3], expected, atol=1e-5, rtol=1e-5)
        assert actual[3].shape == (0,)


@pytest.mark.native_cpu_ci
@pytest.mark.skipif(backend_device_type() != "cpu", reason="CPU CSR validation")
def test_build_graph_csr_rejects_unsorted_destinations() -> None:
    """The optimized CSR builder rejects an invalid destination ordering."""
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="destinations must be sorted"):
        torch.ops.deepmd.build_graph_csr(edge_index, 2, 2)


requires_training_graph = pytest.mark.skipif(
    not has_op(
        "nodes", default_device(), namespace="deepmd_train", allow_composite=False
    ),
    reason="Requires the CUDA training graph operators",
)


@pytest.mark.cuda_ci
@requires_training_graph
def test_training_graph_reference_and_halo_rows() -> None:
    """Only owned sites feed the outputs and subtract their type references."""
    ops = torch.ops.deepmd_train
    with torch.device(default_device()):
        # Two physical frames, an unused storage row and two reference sites.
        types, frame, count, weight, charge = ops.nodes(
            torch.tensor([0, 1, 1, 0, 0, -1]),
            torch.tensor([3, 2]),
            torch.tensor([2, 1]),
            None,
            torch.tensor([[-1, 2], [3, 1]], dtype=torch.float32),
            torch.tensor([[0, 1], [1, 2]], dtype=torch.float32),
            2,
            2,
        )
        assert types.tolist() == [0, 1, 1, 0, 0, 0, 0, 1]
        assert frame.tolist() == [0, 0, 0, 1, 1, 2, 3, 4]
        assert count.tolist() == [2, 1, 0, 1, 1]
        assert weight.tolist() == [1, 1, 0, 1, 0, 0]
        assert charge.tolist() == [[-1, 2], [3, 1], [0, 0], [0, 1], [1, 2]]
        vector = torch.empty((0, 3), dtype=torch.float64)
        saved = [types, frame, count, vector, weight, charge]
        graph = [*saved, types.new_empty((2, 0)), torch.empty(0, dtype=torch.bool)]
        raw = weight.new_tensor([5, 10, 100, 6, 99, 98, 2, 1])[:, None]
        atomic, total, _ = ops.assemble(
            graph,
            raw,
            None,
            None,
            vector.new_zeros(2, 1),
            vector.new_zeros(1),
            None,
            None,
            None,
            None,
            False,
            False,
            True,
            True,
        )
        assert atomic[:, 0].tolist() == [3, 9, 0, 4, 0, 0]
        assert total[:, 0].tolist() == [12, 4]
        seed, _ = ops.output_seed(
            saved, None, vector.new_tensor([[2], [5]]), None, None, False, False
        )
        assert seed[:, 0].tolist() == [2, 2, 0, 5, 0, 0, -7, -2]
        scale = vector.new_tensor([[2, 3], [4, 5]])
        upstream = vector.new_tensor([[1, 2], [3, 4]])
        seeds, _ = ops.output_seed(saved, None, upstream, None, scale, True, False)
        assert seeds.tolist() == [
            [2, 6],
            [4, 10],
            [0, 0],
            [6, 12],
            [0, 0],
            [0, 0],
            [-8, -18],
            [-4, -10],
        ]
        with pytest.raises(RuntimeError, match="statistics"):
            ops.output_seed(saved, None, upstream, None, scale[:1], True, False)
        with pytest.raises(RuntimeError, match="edge vector"):
            ops.output_seed(
                [*saved[:3], vector.T, *saved[4:]],
                None,
                upstream,
                None,
                scale,
                True,
                False,
            )


@pytest.mark.cuda_ci
@requires_training_graph
def test_training_graph_condition_axes() -> None:
    """Expanding isolated references preserves both electronic state axes."""
    with torch.device(default_device()):
        types = torch.arange(3)
        count = torch.ones_like(types)
        state = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.float32)
        reference = state.flip(0)
        nodes = torch.ops.deepmd_train.nodes
        args = types, count, None, None
        charge = nodes(*args, state, reference, 3, 3)[-1]
        torch.testing.assert_close(
            charge, torch.cat((state, state.new_zeros(1, 2), reference))
        )
        with pytest.raises(RuntimeError, match="charge"):
            nodes(*args, state.T.contiguous(), reference, 3, 3)
        with pytest.raises(RuntimeError, match="reference"):
            nodes(*args, state, reference.T.contiguous(), 3, 3)
        with pytest.raises(RuntimeError, match="charge"):
            nodes(*args, state[:0], None, 3, 3)
        assert nodes(*args, state.new_empty(0), None, 3, 3)[-1].shape == (0,)


@pytest.mark.cuda_ci
@requires_training_graph
@pytest.mark.parametrize(
    ("unique", "offset"),
    [(0, 0), (256, 0), (257, 0), (4096, 0), (4097, 0), (4, 65536)],
)
def test_training_graph_pair_indices(unique: int, offset: int) -> None:
    """Empty, block-sorted, device-sorted and wide tables invert every edge."""
    ops = torch.ops.deepmd_train
    with torch.device(default_device()):
        frame = torch.tensor([2, 1, 0])
        state = torch.tensor([[-1, 2], [1, 1], [-1, 2]], dtype=torch.float32)
        state[:, 0] += offset
        # Alternate states for each directed pair. Repeating the keys with
        # node 2 in place of node 0 changes the frame but preserves its state.
        row = torch.arange(unique)
        dst = torch.cat((row % 2, 2 - row % 2)).flip(0)
        pair = (5 * (row // 2) + 3 + offset).repeat(2).flip(0)
        table, uid = ops.dedup_pairs(pair, 65536)
        expected = 5 * torch.arange((unique + 1) // 2) + 3 + offset
        torch.testing.assert_close(table, expected)
        torch.testing.assert_close(table[uid], pair)
        pairs, states, edge, values, node = ops.dedup_keys(frame, dst, pair, state)
        torch.testing.assert_close(values, state[:2])
        torch.testing.assert_close(values[node], state[frame])
        torch.testing.assert_close(
            pairs, torch.cat((expected, expected[: unique // 2]))
        )
        torch.testing.assert_close(states, (row >= expected.numel()).long())
        torch.testing.assert_close(pairs[edge], pair)
        torch.testing.assert_close(states[edge], node[dst])


@pytest.mark.cuda_ci
@requires_training_graph
@pytest.mark.parametrize("offset", [0, 65536])
def test_training_graph_rejects_invalid_indices(offset: int) -> None:
    """A wide electronic state cannot mask invalid frame or node indices."""
    with torch.device(default_device()):
        state = torch.tensor([[offset, 1]], dtype=torch.float32)
        frame = torch.zeros(1, dtype=torch.int64)
        keys = torch.ops.deepmd_train.dedup_keys
        with pytest.raises(RuntimeError, match="node frame"):
            keys(frame - 1, frame[:0], frame[:0], state)
        with pytest.raises(RuntimeError, match="destination"):
            keys(frame, frame - 1, frame, state)
