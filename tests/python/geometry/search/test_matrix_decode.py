# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-local indices, shift vectors and slot validity in Toolkit-Ops matrices."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local.neighborhood import (
    BoundedGeometry,
)
from deepmd.dpmodel.neighbor.local.selection import (
    nlist_distinguish_types,
    type_slots,
)
from deepmd.execution.geometry.batch import (
    build_ranked_graph,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    build_neighbor_list,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.nvalchemi_matrix import (
    NvNeighborList,
    nv_matrix_to_ijs,
)
from tests.support.execution.edges import (
    edge_multiset,
)
from tests.support.pytest.targets import (
    NATIVE_DEVICES,
)


def _edges(
    i: torch.Tensor, j: torch.Tensor, shifts: torch.Tensor, frames: torch.Tensor
) -> list[tuple[int, int, int, tuple[int, ...]]]:
    return sorted(
        (frame, center, neighbor, tuple(shift))
        for frame, center, neighbor, shift in zip(
            frames.tolist(), i.tolist(), j.tolist(), shifts.tolist(), strict=True
        )
    )


class TestNvMatrixDecode:
    def test_two_frames_hand_checked(self) -> None:
        """Only the first num_neighbors entries of each row are valid."""
        nloc = 3
        neighbor_matrix = torch.tensor(
            [[1, 2], [0, 9], [0, 9], [4, 4], [3, 9], [9, 9]],
            dtype=torch.int32,
        )
        num_neighbors = torch.tensor([2, 1, 1, 2, 1, 0], dtype=torch.int32)
        shifts = torch.zeros((6, 2, 3), dtype=torch.int32)
        shifts[0, 1] = torch.tensor([1, 0, -1], dtype=torch.int32)  # edge 0->2

        i, j, s, f = nv_matrix_to_ijs(neighbor_matrix, num_neighbors, shifts, nloc)

        assert i.dtype == j.dtype == s.dtype == f.dtype == torch.int64
        assert _edges(i, j, s, f) == [
            (0, 0, 1, (0, 0, 0)),
            (0, 0, 2, (1, 0, -1)),
            (0, 1, 0, (0, 0, 0)),
            (0, 2, 0, (0, 0, 0)),
            # Two valid slots can describe the same image.
            (1, 0, 1, (0, 0, 0)),
            (1, 0, 1, (0, 0, 0)),
            (1, 1, 0, (0, 0, 0)),
        ]

    def test_empty_no_neighbors(self) -> None:
        """Zero counts suppress all stored entries."""
        neighbor_matrix = torch.full((4, 3), 7, dtype=torch.int32)
        num_neighbors = torch.zeros((4,), dtype=torch.int32)
        shifts = torch.zeros((4, 3, 3), dtype=torch.int32)
        i, j, s, f = nv_matrix_to_ijs(neighbor_matrix, num_neighbors, shifts, 2)
        assert i.shape == (0,) and j.shape == (0,)
        assert s.shape == (0, 3) and f.shape == (0,)

    def test_search_over_real_atoms_only(self) -> None:
        """Lift search indices to batch rows before assigning frame-local indices.

        Frame 0 has two real atoms and one padded site. All three sites of
        frame 1 are real.
        """
        node_index = torch.tensor([0, 1, 3, 4, 5], dtype=torch.int64)
        # Search indices 0..4 address those five atoms in order.
        neighbor_matrix = torch.tensor(
            [
                [1, 9],  # search 0 (batch 0, frame 0 local 0) -> search 1
                [0, 9],  # search 1 (batch 1, frame 0 local 1) -> search 0
                [3, 4],  # search 2 (batch 3, frame 1 local 0) -> search 3, 4
                [2, 9],  # search 3 (batch 4, frame 1 local 1) -> search 2
                [2, 9],  # search 4 (batch 5, frame 1 local 2) -> search 2
            ],
            dtype=torch.int32,
        )
        num_neighbors = torch.tensor([1, 1, 2, 1, 1], dtype=torch.int32)
        shifts = torch.zeros((5, 2, 3), dtype=torch.int32)

        i, j, s, f = nv_matrix_to_ijs(
            neighbor_matrix, num_neighbors, shifts, 3, node_index=node_index
        )
        assert _edges(i, j, s, f) == [
            (0, 0, 1, (0, 0, 0)),
            (0, 1, 0, (0, 0, 0)),
            (1, 0, 1, (0, 0, 0)),
            (1, 0, 2, (0, 0, 0)),
            (1, 1, 0, (0, 0, 0)),
            (1, 2, 0, (0, 0, 0)),
        ]

    def test_random_vs_oracle(self) -> None:
        """The valid prefix of each row determines the edge multiplicity."""
        rng = np.random.default_rng(11)
        nf, nloc, mn = 3, 4, 5
        total = nf * nloc
        num = rng.integers(0, mn + 1, size=total)
        mat = np.zeros((total, mn), dtype=np.int64)
        shf = rng.integers(-2, 3, size=(total, mn, 3))
        oracle = []
        for dst in range(total):
            frame = dst // nloc
            for slot in range(mn):
                # batch isolation: valid srcs share the center's frame
                src = int(rng.integers(frame * nloc, (frame + 1) * nloc))
                mat[dst, slot] = src
                if slot < num[dst]:
                    oracle.append(
                        (
                            frame,
                            dst % nloc,
                            src % nloc,
                            tuple(int(x) for x in shf[dst, slot]),
                        )
                    )
        inputs = (
            torch.from_numpy(mat).to(torch.int32),
            torch.from_numpy(num).to(torch.int32),
            torch.from_numpy(shf).to(torch.int32),
            nloc,
        )
        plain = nv_matrix_to_ijs(*inputs)
        assert _edges(*plain) == sorted(oracle)
        # Lifting through an identity map preserves both edge order and geometry.
        lifted = nv_matrix_to_ijs(*inputs, node_index=torch.arange(total))
        torch.testing.assert_close(lifted, plain)


@pytest.mark.skipif(not is_nv_available("cpu"), reason="NV CPU search unavailable")
def test_nearest_per_type_is_independent_of_batch_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the second frame can overflow the total budget of two neighbors."""
    from nvalchemiops.torch import (
        neighbors,
    )

    search = neighbors.neighbor_list
    widths = []

    def record(*args: object, **kwargs: object) -> tuple:
        widths.append(kwargs["max_neighbors"])
        return search(*args, **kwargs)

    monkeypatch.setattr(neighbors, "neighbor_list", record)
    coord = torch.zeros((2, 4, 3), dtype=torch.float64)
    coord[:, :, 0] = torch.tensor([0.0, 2.0, 1.0, 10.0])
    atype = torch.tensor([[1, 0, 0, 1]] * 2)
    rcut, sel = 2.5, [1, 1]
    builder = NvNeighborList()
    for last_x in (10.0, 1.5):
        coord[1, 3, 0] = last_x
        native = build_neighbor_list(coord, atype, 4, rcut, sel)
        widths.clear()
        _, types, nlist, _ = builder.build(coord, atype, None, rcut, sel)
        if last_x == 1.5:
            assert widths == [2, 3]
        selected = nlist_distinguish_types(nlist, types, sel)
        torch.testing.assert_close(selected, native)
        widths.clear()
        graph = build_ranked_graph(
            BoundedGeometry(
                rcut,
                tuple(sel),
                False,
                edge_precision="float64",
            ),
            coord,
            atype,
            None,
            neighbor_list=builder,
        )
        assert widths == [3 if last_x == 1.5 else 2]
        for species, slots in enumerate(type_slots(graph, atype.flatten(), sel)):
            src, dst = graph.edge_index[:, slots.edges]
            expected = native[:, :, species]
            frame, center = torch.where(expected >= 0)
            torch.testing.assert_close(dst, frame * 4 + center)
            torch.testing.assert_close(src, frame * 4 + expected[frame, center])


class TestNvBuilderOnPaddedBatches:
    """The search sees only real atoms and restores the padded row indices."""

    def test_no_real_atoms(self) -> None:
        """Empty batches and padding preserve the node axis and zero derivatives."""
        from deepmd.execution.search.nvalchemi_matrix import (
            build_neighbor_graph_nv,
        )

        for nf, width in ((0, 4), (2, 0), (2, 4)):
            coord = torch.zeros(nf, width, 3, dtype=torch.float64, requires_grad=True)
            atype = torch.full((nf, width), -1)
            graph = build_neighbor_graph_nv(coord, atype, None, 4.0, canonicalize=True)
            assert graph.n_node.tolist() == [width] * nf
            assert graph.destination_row_ptr.tolist() == [0] * (nf * width + 1)
            assert not graph.edge_mask.any()
            (grad,) = torch.autograd.grad(graph.edge_vec.sum(), coord)
            torch.testing.assert_close(grad, torch.zeros_like(coord))

    @staticmethod
    def _batch(
        nlocs: tuple[int, ...], boxlen: float = 9.0, seed: int = 0
    ) -> tuple[torch.Tensor, ...]:
        rng = np.random.default_rng(seed)
        width = max(nlocs)
        coord = np.zeros((len(nlocs), width, 3))
        atype = np.full((len(nlocs), width), -1, dtype=np.int64)
        for frame, nloc in enumerate(nlocs):
            coord[frame, :nloc] = rng.uniform(0.0, boxlen, (nloc, 3))
            atype[frame, :nloc] = rng.integers(0, 2, nloc)
        return (
            torch.tensor(coord),
            torch.tensor(atype),
            torch.tensor(np.tile(np.eye(3)[None] * boxlen, (len(nlocs), 1, 1))),
        )

    @pytest.mark.skipif(
        not is_nv_available("cpu"), reason="NVALCHEMI CPU search unavailable"
    )
    @pytest.mark.parametrize(
        ("nlocs", "boxlen"),
        [((6, 6, 6), 9.0), ((4, 7, 3), 9.0), ((5, 9, 2), 6.0)],
        ids=["uniform", "mixed-nloc", "mixed-nloc-dense-box"],
    )
    def test_matches_the_dense_builder(
        self, nlocs: tuple[int, ...], boxlen: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepmd.execution.search import nvalchemi_matrix as nv_graph_builder

        coord, atype, box = self._batch(nlocs, boxlen)
        searched: list[int] = []
        original = nv_graph_builder.nv_search_matrix

        def spy(*args: object, **kwargs: object) -> tuple:
            result = original(*args, **kwargs)
            searched.append(int(result[2].shape[0]))
            return result

        monkeypatch.setattr(nv_graph_builder, "nv_search_matrix", spy)
        dense = build_neighbor_graph(coord, atype, box, 4.0)
        nv = nv_graph_builder.build_neighbor_graph_nv(coord, atype, box, 4.0)
        assert searched == [sum(nlocs)]
        assert edge_multiset(nv) == edge_multiset(dense)
        np.testing.assert_array_equal(nv.n_node.numpy(), dense.n_node.numpy())


@pytest.mark.parametrize("device", NATIVE_DEVICES)
@pytest.mark.parametrize("count_dtype", [torch.int32, torch.int64])
def test_matrix_to_graph(device: str, count_dtype: torch.dtype) -> None:
    """Packing permits output overflow but requires complete input rows."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not has_op("neighbor_matrix_to_csr_out", device, allow_composite=False):
        pytest.skip(f"Matrix packing is unavailable on {device}")
    x = torch.tensor(
        [[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0], [4.0, 0, 0], [1.0, 1, 0]],
        device=device,
        dtype=torch.float64,
    )
    cell = x.new_tensor(
        [
            [[1.0, 0, 0], [0.25, 1.0, 0], [0, 0, 4.0]],
            [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]],
            [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]],
        ]
    )
    cell[1] = float("nan")
    cell[2, 1:] = float("nan")
    pbc = x.new_tensor([[1, 1, 1], [0, 0, 0], [1, 0, 0]], dtype=torch.bool)
    frame = x.new_tensor([0, 0, 0, 1, 1, 2], dtype=torch.int32)
    matrix = frame.new_tensor(
        [
            [0, 1, 2, -1, 6],
            [0, 2, 1, 3, -1],
            [1, 0, 0, 0, 0],
            [4, 3, 3, 3, 3],
            [3, 3, 3, 3, 3],
            [5, 5, 5, 5, 5],
        ]
    )
    shifts = matrix.new_zeros((*matrix.shape, 3))
    shifts[0, 0, 1] = shifts[5, 0, 0] = 1
    shifts[5, 1, 0] = 2  # The second image lies exactly on the cutoff.
    shifts[5, 2, 0] = 3  # The outer skin also contains a more distant image.
    degrees = frame.new_tensor([5, 5, 2, 1, 0, 3], dtype=count_dtype)
    types = frame.new_tensor([0, 0, 1, 0, 0, 0], dtype=torch.long)
    keep = torch.eye(2, device=device, dtype=torch.bool)

    def pack(
        counts: torch.Tensor, k: int, slots: int, canonical: bool
    ) -> tuple[torch.Tensor, ...]:
        n = len(counts)
        rows = types.new_empty(n + 1)
        src = types.new_empty(slots, dtype=torch.int32 if canonical else torch.long)
        vectors = x.new_empty(
            (slots, 3), dtype=torch.float32 if canonical else torch.float64
        )
        total = types.new_empty(())
        dst = types.new_empty(slots)
        mask = types.new_empty(slots, dtype=torch.bool)
        order = types.new_empty(slots)
        ptr = torch.empty_like(rows)
        torch.ops.deepmd.neighbor_matrix_to_csr_out(
            x[:n],
            frame[:n],
            matrix[:n, :k].contiguous(),
            counts,
            shifts[:n, :k].contiguous(),
            cell,
            pbc,
            types[:n],
            keep if k else None,
            2.0,
            rows,
            src.view(torch.uint8).reshape(slots, 4) if canonical else src,
            vectors,
            total,
            None if canonical else dst,
            None if canonical else mask,
            None if canonical else ptr,
            None if canonical else order,
        )
        return rows, src, vectors, total, dst, mask, order, ptr

    # An overflowing output still reports the required number of edges.
    for n, k, slots, expected_total, active in (
        (0, 0, 2, 0, 0),
        (6, 0, 2, 0, 0),
        (6, 5, 2, 6, 0),
        (6, 5, 16, 6, 6),
    ):
        counts = degrees[:n] if k else degrees.new_zeros(n)
        for canonical in (True, False):
            row, src, vec, total, dst, mask, order, ptr = pack(
                counts, k, slots, canonical
            )
            assert int(total) == expected_total
            assert row.tolist() == ([0, 2, 3, 3, 4, 4, 6] if active else [0] * (n + 1))
            if not canonical:
                assert mask.tolist() == [True] * active + [False] * (slots - active)
                assert dst[:active].tolist() == [0, 0, 1, 3, 5, 5][:active]
                assert dst[active:].tolist() == src[active:].tolist()
                assert order.tolist() == ([0, 2, 1, 3, 4, 5] if active else []) + list(
                    range(active, slots)
                )
                assert ptr.tolist() == (
                    [0, 2, 3, 3, 3, 4, 6] if active else [0] * (n + 1)
                )
            if active:
                assert src[:6].tolist() == [0, 1, 0, 4, 5, 5]
                assert vec[:6].tolist() == [
                    [0.25, 1, 0],
                    [1, 0, 0],
                    [-1, 0, 0],
                    [1, 0, 0],
                    [1, 0, 0],
                    [2, 0, 0],
                ]
            assert src[active:].tolist() == [
                i % max(1, n) for i in range(active, slots)
            ]
            assert not vec[active:].any()

    # A device assertion invalidates the CUDA context of the test process.
    if device == "cpu":
        overflow = 6 if count_dtype == torch.int32 else 2**32 + 1
        for k, count in [(5, -1), (5, overflow), (0, 1)]:
            degrees[0] = count
            with pytest.raises(RuntimeError, match="MATRIX num_neighbors"):
                pack(degrees, k, 16, True)
