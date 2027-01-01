# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from itertools import (
    product,
)

import numpy as np
import pytest
import torch

from deepmd.atomistic.cell import (
    inter2phys,
)
from deepmd.dpmodel.neighbor.local.dense import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.local.selection import (
    build_multiple_neighbor_list,
    format_nlist,
    nlist_distinguish_types,
    rank_candidate_rows,
)
from deepmd.execution.search.dense import (
    build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)


def _reference_type_neighbor_list(
    coord: np.ndarray,
    atype: np.ndarray,
    nloc: int,
    rcut: float,
    sel: list[int],
) -> np.ndarray:
    """Build a distance-sorted reference with the runtime global cap."""
    coord = np.asarray(coord).reshape(coord.shape[0], -1, 3)
    expected = np.full((coord.shape[0], nloc, sum(sel)), -1, dtype=np.int64)
    offsets = np.cumsum([0, *sel])
    for frame in range(coord.shape[0]):
        for center in range(nloc):
            if atype[frame, center] < 0:
                continue
            distances = np.linalg.norm(coord[frame] - coord[frame, center], axis=-1)
            candidates = [
                atom
                for atom in range(coord.shape[1])
                if atom != center
                and atype[frame, atom] >= 0
                and distances[atom] <= rcut
            ]
            candidates.sort(key=lambda atom: (distances[atom], atom))
            candidates = candidates[: sum(sel)]
            for type_index, limit in enumerate(sel):
                selected = [
                    atom for atom in candidates if atype[frame, atom] == type_index
                ]
                selected = selected[:limit]
                expected[
                    frame,
                    center,
                    offsets[type_index] : offsets[type_index] + len(selected),
                ] = selected
    return expected


@pytest.mark.parametrize(
    ("row", "sort", "expected"),
    [
        pytest.param([1, 3, -1, 2, 4], False, [1, 3, -1, 2, -1], id="equal"),
        pytest.param([1, 3, -1, 2], False, [1, 3, -1, 2, -1], id="short"),
        pytest.param([1, 3, -1, 2], True, [1, 2, 3, -1, -1], id="short-sorted"),
        pytest.param([-1], True, [-1] * 5, id="empty"),
        pytest.param([4, 3, -1, -1, 1, 2], False, [1, 2, 3, -1, -1], id="long"),
    ],
)
def test_mixed_slots(row: list[int], sort: bool, expected: list[int]) -> None:
    """Only sorted rows close gaps, preserving the order of equidistant images."""
    coord = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, -2, 0], [2.3, 0, 0]]])
    rows = format_nlist(coord, np.array([[row]]), 5, 2.1, extra_nlist_sort=sort)
    np.testing.assert_array_equal(rows, [[expected]])


def test_type_slots_after_formatting() -> None:
    coord = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, -2, 0]]], dtype=float)
    rows = format_nlist(coord, np.array([[[1, 3, -1, 2]]]), 5, 2.1)
    typed = nlist_distinguish_types(rows, np.array([[0, 0, 1, 0]]), [3, 2])
    np.testing.assert_array_equal(typed, [[[1, 3, -1, 2, -1]]])


@pytest.mark.parametrize(
    ("positions", "sel", "typed", "expected"),
    [
        ([0, 1, 1.5, 2.5, 2], [2, 1], True, [1, 2, 4]),
        ([0, 1, 1.5, 2, 2.5], [1, 2], True, [1, -1, -1]),
        ([0, 1, 1.5, 2, 2.5], [1, 2], False, [1, 2, 3]),
    ],
)
def test_mixed_limit_precedes_type_quotas(
    positions: list[float], sel: list[int], typed: bool, expected: list[int]
) -> None:
    coord = np.zeros((1, len(positions), 3))
    coord[0, :, 0] = positions
    rows = build_neighbor_list(
        coord, np.array([[0, 0, 0, 0, 1]]), 1, 3.0, sel, distinguish_types=typed
    )
    np.testing.assert_array_equal(rows, [[expected]])


def test_type_quotas_with_ghosts_ties_and_virtual_atoms() -> None:
    coord = np.array(
        [
            [[0, 0, 0], [0, 2, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0.5, 0.5, 0]],
            [
                [0, 0, 0],
                [0, 2.5, 0],
                [1.2, 0, 0],
                [-1.2, 0, 0],
                [0, 1.1, 0],
                [0.4, 0.4, 0],
            ],
        ]
    )
    atype = np.array([[0, 1, 0, 0, 1, -1]] * 2)
    rows = build_neighbor_list(coord, atype, 2, 3.0, [3, 2])
    expected = _reference_type_neighbor_list(coord, atype, 2, 3.0, [3, 2])
    np.testing.assert_array_equal(rows, expected)


class TestNeighList(unittest.TestCase):
    def setUp(self) -> None:
        self.nf = 3
        self.nloc = 3
        self.ns = 5 * 5 * 3
        self.nall = self.ns * self.nloc
        cell = np.array([[1, 0, 0], [0.4, 0.8, 0], [0.1, 0.3, 2.1]])
        fractional = np.array([[0, 0, 0], [0, 0, 0], [0.5, 0.5, 0.1]])
        self.cell = np.tile(cell.reshape(1, 9), (self.nf, 1))
        self.coord = np.tile(inter2phys(fractional, cell).reshape(1, -1), (self.nf, 1))
        self.atype = np.tile(np.array([-1, 0, 1], dtype=np.int32), (self.nf, 1))
        self.rcut = 1.01
        self.prec = 1e-10
        self.nsel = [10, 10]
        self.ref_nlist = np.array(
            [
                [-1] * sum(self.nsel),
                [1, 1, 1, 1, 1, 1, -1, -1, -1, -1, 2, 2, 2, 2, -1, -1, -1, -1, -1, -1],
                [1, 1, 1, 1, -1, -1, -1, -1, -1, -1, 2, 2, 2, 2, 2, 2, -1, -1, -1, -1],
            ]
        )

    def test_image_owners_by_species(self) -> None:
        ecoord, eatype, mapping = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, self.rcut
        )
        for typed in (False, True):
            with self.subTest(typed=typed):
                rows = build_neighbor_list(
                    ecoord,
                    eatype,
                    self.nloc,
                    self.rcut,
                    self.nsel if typed else sum(self.nsel),
                    distinguish_types=typed,
                )
                np.testing.assert_array_equal(
                    rows, np.broadcast_to(rows[0], rows.shape)
                )
                owners = np.take_along_axis(mapping[:, None, :], rows, axis=2)
                owners[rows < 0] = -1
                expected = np.broadcast_to(self.ref_nlist, owners.shape)
                cuts = np.cumsum(self.nsel)[:-1] if typed else []
                for group, reference in zip(
                    np.split(owners, cuts, axis=-1),
                    np.split(expected, cuts, axis=-1),
                    strict=True,
                ):
                    np.testing.assert_array_equal(np.sort(group), np.sort(reference))

    def test_build_multiple_nlist(self) -> None:
        small, large = (1.01, 20), (2.01, 80)
        coord, types, _ = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, large[0]
        )
        rows = build_neighbor_list(
            coord, types, self.nloc, large[0], large[1] - 1, distinguish_types=False
        )
        expected = build_neighbor_list(
            coord, types, self.nloc, *small, distinguish_types=False
        )
        lists = build_multiple_neighbor_list(coord, rows, [small, large])
        np.testing.assert_array_equal(lists[small], expected)
        np.testing.assert_array_equal(
            lists[large], np.pad(rows, ((0, 0), (0, 0), (0, 1)), constant_values=-1)
        )

    def test_extend_coord(self) -> None:
        # Rotate the last frame so its shifts require its own inverse lattice.
        cells = self.cell.reshape(self.nf, 3, 3)
        cells[-1, :, :2] *= -1
        self.coord[-1].reshape(-1, 3)[:, :2] *= -1
        ecoord, eatype, mapping = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, self.rcut
        )
        self.assertEqual(list(ecoord.shape), [self.nf, self.nall * 3])
        np.testing.assert_array_equal(eatype, np.tile(self.atype, (1, self.ns)))
        np.testing.assert_array_equal(
            mapping, np.tile(np.arange(self.nloc), (self.nf, self.ns))
        )
        np.testing.assert_allclose(
            ecoord[:, : self.nloc * 3], self.coord, rtol=self.prec, atol=self.prec
        )
        shifts = ecoord.reshape(self.nf, self.nall, 3) - np.tile(
            self.coord.reshape(self.nf, self.nloc, 3), (1, self.ns, 1)
        )
        fractional = shifts @ np.linalg.inv(cells)
        lattice = np.rint(fractional)
        np.testing.assert_allclose(fractional, lattice, rtol=self.prec, atol=self.prec)
        np.testing.assert_array_equal(lattice[0], lattice[1])
        expected = list(product(range(-2, 3), range(-2, 3), range(-1, 2)))
        for frame in lattice.reshape(self.nf, self.ns, self.nloc, 3):
            for atom in range(self.nloc):
                self.assertEqual(sorted(map(tuple, frame[:, atom])), expected)


@pytest.mark.parametrize(
    ("types", "rows", "expected"),
    [
        ([[0, 1]], [[[0, 1]]], [[[0, -1, -1, 1, -1, -1]]]),
        (
            [[0, 1, 2, 0, 1, 2, 0], [2, 0, 1, 1, 0, -1, 2]],
            [
                [[4, 1, 5, 0, -1, 6], [2, 3, 6, 0, 1, 5]],
                [[3, 5, 2, 6, 1, 0], [-1] * 6],
            ],
            [
                [[0, 6, -1, 4, 5, -1], [3, 6, 0, 1, 2, 5]],
                [[1, -1, -1, 3, 6, 0], [-1] * 6],
            ],
        ),
        (
            [[1, 2, 0, 0, 2, 1, 0, 2, -1]],
            [
                [
                    [7, 6, 0, 8, 2, 1, 5],
                    [4, 7, 1, -1, 3, 6, 2],
                    [5, -1, 8, -1, -1, -1, -1],
                ]
            ],
            [[[6, 2, -1, 0, 7, 1], [3, 6, 2, -1, 4, 7], [-1, -1, -1, 5, -1, -1]]],
        ),
    ],
)
def test_asymmetric_type_quotas(types: list, rows: list, expected: list) -> None:
    result = nlist_distinguish_types(np.array(rows), np.array(types), [3, 1, 2])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("shape", "nall", "sel"),
    [((2, 0, 6), 0, [3, 1, 2]), ((2, 3, 0), 5, [0, 0, 0]), ((0, 3, 6), 5, [3, 1, 2])],
)
def test_empty_type_slots(shape: tuple[int, ...], nall: int, sel: list[int]) -> None:
    rows = np.empty(shape, dtype=np.int64)
    types = np.zeros((shape[0], nall), dtype=np.int64)
    assert nlist_distinguish_types(rows, types, sel).shape == shape


def test_sparse_rows_with_large_image_indices() -> None:
    """The last image competes with the first two for species-specific slots."""
    nloc, nall = 512, 65536
    atype = (np.arange(nall, dtype=np.int64) % 2)[None, :]
    nlist = np.full((1, nloc, 6), -1, dtype=np.int64)
    nlist[0, :, :3] = [0, nall - 1, 2]
    out = nlist_distinguish_types(nlist, atype, [2, 2])
    expected = np.broadcast_to([0, 2, nall - 1, -1], (1, nloc, 4))
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize(("dtype", "first"), [(torch.float32, 1), (torch.float64, 2)])
def test_rank_precision_and_full_row(dtype: torch.dtype, first: int) -> None:
    """Round distances before tie breaking and preserve every full-row candidate."""
    # The first pair ties only in single precision. Empty rows and invalid
    # candidates cannot hide a late candidate from a full-width row.
    distance = torch.tensor(
        [1.00000005, torch.inf, 1.00000001, 128.0 - 2**-26, 128.0, 128.0],
        device=default_device(),
        dtype=dtype,
    )
    owners = torch.tensor(
        [1, 0, 2, 2**24 - 1, 2**24, 2**24 + 1], device=default_device()
    )
    counts = owners.new_tensor([3, 0, 3])
    edges, slots = rank_candidate_rows(distance, counts, 3, 128.0, owners=owners)
    assert slots.tolist() == [0, 1, 0, 1, 2]
    assert owners[edges].tolist() == [first, 3 - first, 2**24 - 1, 2**24, 2**24 + 1]
