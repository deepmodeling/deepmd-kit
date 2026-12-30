# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the pair-clearance frame filter."""

import itertools
import tempfile
import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np

from deepmd.data import distance as distance_mod
from deepmd.data.batch import (
    next_training_batch,
)
from deepmd.data.distance import (
    compute_min_pair_margin_batch,
    compute_min_pair_margin_single,
    pair_half_thresholds,
)
from deepmd.data.group import (
    bind_batches,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.data.sources import (
    get_data,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

# A unit pair threshold makes the margin equal to the distance in angstrom.
UNIT_HALF = np.full(8, 0.5)


class TestComputeMinPairMarginSingle(unittest.TestCase):
    """Test minimum pair margin computation on a unit length scale."""

    def test_three_atoms_no_pbc(self) -> None:
        """The closest pair consists of the last two atoms."""
        coord = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.05, 0, 0]])
        atype = np.array([0, 0, 1])
        dist = compute_min_pair_margin_single(coord, None, atype, UNIT_HALF)
        np.testing.assert_almost_equal(dist, 0.05)

    def test_pbc_minimum_image(self) -> None:
        """Two atoms near opposite edges of a 10 Å cubic box.

        Real-space distance is 9.0 Å, but minimum image distance is 1.0 Å.
        """
        coord = np.array([0.5, 5.0, 5.0, 9.5, 5.0, 5.0])
        box = np.array([10.0, 0, 0, 0, 10.0, 0, 0, 0, 10.0])
        atype = np.array([0, 0])
        dist = compute_min_pair_margin_single(coord, box, atype, UNIT_HALF)
        np.testing.assert_almost_equal(dist, 1.0)

    def test_pbc_triclinic(self) -> None:
        """The nearest image differs by 0.04 times the tilted second lattice vector."""
        box = np.array([[10.0, 0, 0], [2.0, 10.0, 0], [0, 0, 10.0]])
        coord = np.array([0.02, 0.98])[:, None] * box[1]
        dist = compute_min_pair_margin_single(
            coord, box.ravel(), np.array([0, 0]), UNIT_HALF
        )
        np.testing.assert_almost_equal(dist, 0.04 * np.sqrt(104), decimal=5)

    def test_virtual_atoms_excluded(self) -> None:
        coord = np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 2.0, 0.0, 0.0])
        atype = np.array([0, -1, 1])
        dist = compute_min_pair_margin_single(coord, None, atype, UNIT_HALF)
        np.testing.assert_almost_equal(dist, 2.0)

    def test_fewer_than_two_real_atoms(self) -> None:
        coord = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        for types in ([0, -1], [-1, -1]):
            with self.subTest(types=types):
                dist = compute_min_pair_margin_single(
                    coord, None, np.array(types), UNIT_HALF
                )
                self.assertEqual(dist, np.inf)

    def test_a_pair_at_the_edge_of_its_window_reports_one(self) -> None:
        """A frame whose closest pair sits exactly on its window reads one."""
        coord = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0])
        atype = np.array([0, 0, 0])
        dist = compute_min_pair_margin_single(coord, None, atype, UNIT_HALF)
        np.testing.assert_almost_equal(dist, 1.0)

    def test_multi_block_iteration(self) -> None:
        """Compare a large frame with all pairwise distances."""
        rng = np.random.default_rng(42)
        nloc = 600
        coord = rng.uniform(0.0, 100.0, (nloc, 3))
        atype = np.zeros(nloc, dtype=np.int64)
        diff = coord[:, np.newaxis, :] - coord[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        ref = dist.min()

        actual = compute_min_pair_margin_single(coord, None, atype, UNIT_HALF)
        np.testing.assert_almost_equal(actual, ref, decimal=10)

    def test_coincident_atoms_zero(self) -> None:
        """Coincident real atoms should return exactly zero."""
        coord = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        atype = np.array([0, 0, 0])
        dist = compute_min_pair_margin_single(coord, None, atype, UNIT_HALF)
        self.assertEqual(dist, 0.0)

    def test_pbc_triclinic_nearest_image_beyond_fractional_cube(self) -> None:
        """A triclinic pair inside [-1/2, 1/2]^3 can still be closer via a lattice shift."""
        box = np.array([[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 6.0]])
        coord = np.array([[0.0, 0.0, 0.0], [0.48, 0.2, 0.0]]) @ box
        atype = np.array([0, 0])
        expected = float(
            np.linalg.norm(coord[1] - coord[0] + np.array([-1, 0, 0]) @ box)
        )
        half = np.array([0.5])
        for screened in (False, True):
            with self.subTest(screened=screened):
                single = compute_min_pair_margin_single(
                    coord, box, atype, half, screened=screened
                )
                batch = compute_min_pair_margin_batch(
                    coord[None], box[None], atype[None], half, screened=screened
                )
                np.testing.assert_allclose(single, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(batch, [expected], rtol=1e-12, atol=1e-12)

        # Through the dataset readers, the violating frame is filtered out in
        # training and carries its exact margin in statistics.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "set.000").mkdir()
            (path / "type.raw").write_text("0 0\n")
            (path / "type_map.raw").write_text("H\n")
            np.save(path / "set.000/coord.npy", coord.reshape(1, -1))
            np.save(path / "set.000/box.npy", box.reshape(1, -1))
            config = {"systems": str(path), "batch_size": 1, "min_pair_dist": 1.0}
            data = get_data(config, ["H"], seed=6)
            filtered = bind_batches(data, [], ragged=False, transform=None)
            self.assertTrue(filtered)
            with self.assertRaisesRegex(RuntimeError, "minimum pair distance filter"):
                next_training_batch(data, filter_enabled=filtered)
            with self.assertRaisesRegex(RuntimeError, "minimum pair distance filter"):
                make_stat_input(data, 1, filter_enabled=filtered)
            unfiltered = make_stat_input(data, 1, filter_enabled=False)
            np.testing.assert_allclose(
                unfiltered[0]["pair_margin"],
                [[expected]],
                rtol=8 * np.finfo(GLOBAL_NP_FLOAT_PRECISION).eps,
                atol=1e-12,
            )

    def test_skew_cell_and_unwrapped_coords(self) -> None:
        """Sheared bases with orthogonal Minkowski reductions resolve distant shifts."""
        skew = np.array([[1.0, 0.0, 0.0], [2.0, 0.125, 0.0], [0.0, 0.0, 8.0]])
        # Shift [-2, 1, 0] @ skew = [0, 0.125, 0]; place atom 1 near half that vector
        # plus an unwrapped multiple of the lattice.
        coord = (
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0625, 0.0]])
            + np.array([[0.0, 0.0, 0.0], [-5.0, 3.0, 0.0]]) @ skew
        )
        atype = np.array([0, 0])
        with patch.object(
            distance_mod,
            "_refine_voronoi_d2",
            wraps=distance_mod._refine_voronoi_d2,
        ) as spy:
            single = compute_min_pair_margin_single(coord, skew, atype, UNIT_HALF)
            batch = compute_min_pair_margin_batch(
                np.tile(coord, (10, 1, 1)),
                np.tile(skew.ravel(), (10, 1)),
                np.zeros((10, 2), dtype=np.int64),
                UNIT_HALF,
            )
            np.testing.assert_allclose(single, 0.0625, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                batch, np.full(10, 0.0625), rtol=1e-12, atol=1e-12
            )
            self.assertEqual(spy.call_count, 0)

    def test_fast_paths_skip_voronoi_refinement(self) -> None:
        """Orthogonal cells and small screened thresholds bypass extra shift scans."""
        triclinic = np.array([[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 6.0]])
        # Minimum face height is 4 / sqrt(5) ~= 1.789; half-height ~= 0.894.
        coord = np.array([[0.0, 0.0, 0.0], [0.48, 0.2, 0.0]]) @ triclinic
        atype = np.array([0, 0])
        ortho = np.diag([4.0, 5.0, 6.0])
        ortho_coord = np.array([[0.0, 0.0, 0.0], [1.9, 2.4, 2.9]])

        with patch.object(
            distance_mod,
            "_refine_voronoi_d2",
            wraps=distance_mod._refine_voronoi_d2,
        ) as spy:
            # Orthogonal cell skips refinement even with an exact scan.
            compute_min_pair_margin_single(
                ortho_coord, ortho, atype, np.array([2.0]), screened=False
            )
            compute_min_pair_margin_batch(
                np.tile(ortho_coord, (10, 1, 1)),
                np.tile(ortho.ravel(), (10, 1)),
                np.zeros((10, 2), dtype=np.int64),
                np.array([2.0]),
                screened=False,
            )
            # Screened scan with threshold 0.5 <= h_min / 2 skips refinement.
            small_half = pair_half_thresholds(0.5, 1)
            m_single = compute_min_pair_margin_single(
                coord, triclinic, atype, small_half, screened=True
            )
            m_batch = compute_min_pair_margin_batch(
                np.tile(coord, (10, 1, 1)),
                np.tile(triclinic.ravel(), (10, 1)),
                np.zeros((10, 2), dtype=np.int64),
                small_half,
                screened=True,
            )
            self.assertGreaterEqual(m_single, 1.0)
            self.assertTrue((m_batch >= 1.0).all())
            # Exact scan with a pair already below h_min / 2 skips refinement.
            close = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]])
            np.testing.assert_allclose(
                compute_min_pair_margin_single(close, triclinic, atype, UNIT_HALF),
                0.4,
                rtol=1e-12,
            )
            self.assertEqual(spy.call_count, 0)

            # Threshold 1.0 > h_min / 2 must trigger refinement and reject the pair.
            tight = compute_min_pair_margin_batch(
                np.tile(coord, (10, 1, 1)),
                np.tile(triclinic.ravel(), (10, 1)),
                np.zeros((10, 2), dtype=np.int64),
                pair_half_thresholds(1.0, 1),
                screened=True,
            )
            self.assertTrue((tight < 1.0).all())
            self.assertGreater(spy.call_count, 0)

    def test_a_screened_scan_keeps_the_side_of_the_window(self) -> None:
        """A passing frame keeps its minimum. Any violating pair can reject a frame."""
        grid = np.arange(9) * 2.0
        coord = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
        coord = coord.reshape(-1, 3)
        atype = np.zeros(coord.shape[0], dtype=np.int64)
        clear = compute_min_pair_margin_single(coord, None, atype, UNIT_HALF)
        self.assertGreater(clear, 1.0)
        self.assertEqual(
            compute_min_pair_margin_single(
                coord, None, atype, UNIT_HALF, screened=True
            ),
            clear,
        )

        # One pair inside the window early in the scan, a closer one late.
        coord[1] = coord[0] + np.array([0.7, 0.0, 0.0])
        coord[721] = coord[720] + np.array([0.2, 0.0, 0.0])
        np.testing.assert_allclose(
            compute_min_pair_margin_single(coord, None, atype, UNIT_HALF),
            0.2,
            rtol=1e-12,
        )
        screened = compute_min_pair_margin_single(
            coord, None, atype, UNIT_HALF, screened=True
        )
        self.assertTrue(np.isclose(screened, [0.2, 0.7], rtol=1e-12, atol=0).any())


class TestComputeMinPairMarginBatch(unittest.TestCase):
    """The batched scan gives every frame the margin of the single scan."""

    @staticmethod
    def _frames(
        counts: list[int],
        seed: int,
        *,
        periodic: bool = True,
        virtual: bool = False,
        clustered: bool = False,
    ) -> tuple[list[np.ndarray], np.ndarray | None, list[np.ndarray]]:
        """Build frames of random geometry, one cell each."""
        rng = np.random.default_rng(seed)
        coords, cells, types = [], [], []
        for count in counts:
            cell = np.diag([7.0, 8.5, 11.0]) + 0.6 * rng.standard_normal((3, 3))
            fractional = rng.uniform(0.0, 1.0, (count, 3))
            if clustered:
                # Two tight clusters half a cell apart: the closest pair of a
                # frame may cross the periodic boundary either way.
                fractional[: count // 2] *= 0.05
                fractional[count // 2 :] = 0.55 + 0.05 * fractional[count // 2 :]
            coord = fractional @ cell
            if count > 1 and rng.random() < 0.5:
                # Half the frames hold a pair far below any plausible bound.
                coord[1] = coord[0] + 0.05 * rng.standard_normal(3)
            atype = rng.integers(0, 4, count)
            if virtual:
                atype[rng.random(count) < 0.25] = -1
            coords.append(coord)
            cells.append(cell.reshape(9) if periodic else None)
            types.append(atype)
        boxes = np.stack(cells) if periodic else None
        return coords, boxes, types

    def _assert_matches_single(
        self,
        coords: list[np.ndarray],
        boxes: np.ndarray | None,
        types: list[np.ndarray],
        half: np.ndarray = UNIT_HALF,
        *,
        n_node: np.ndarray | None = None,
    ) -> None:
        expected = []
        for frame, (coord, atype) in enumerate(zip(coords, types, strict=True)):
            box = boxes[frame] if boxes is not None and boxes[frame].any() else None
            expected.append(compute_min_pair_margin_single(coord, box, atype, half))
        pack = np.stack if n_node is None else np.concatenate
        got = compute_min_pair_margin_batch(
            pack(coords), boxes, pack(types), half, n_node=n_node
        )
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    def test_matches_the_single_frame_scan(self) -> None:
        for periodic in (True, False):
            for virtual in (False, True):
                for clustered in (False, True):
                    with self.subTest(
                        periodic=periodic, virtual=virtual, clustered=clustered
                    ):
                        self._assert_matches_single(
                            *self._frames(
                                [14] * 17,
                                seed=3,
                                periodic=periodic,
                                virtual=virtual,
                                clustered=clustered,
                            )
                        )

    def test_ragged_batch_matches_the_single_frame_scan(self) -> None:
        sizes = [5, 12, 2, 9, 12]
        coords, boxes, types = self._frames(sizes, seed=5)
        self._assert_matches_single(coords, boxes, types, n_node=np.array(sizes))

    def test_periodic_threshold_is_independent_of_batch_partition(self) -> None:
        """A pair at the threshold passes, its immediate predecessor fails."""
        cutoff = 0.8
        half = pair_half_thresholds(cutoff, 1)
        distances = [np.nextafter(cutoff, 0.0), cutoff, np.nextafter(cutoff, 1.0)]
        for nframes in (4, 8):
            coord = np.zeros((nframes, 2, 3))
            coord[:, 1, 0] = np.resize(distances, nframes)
            margins = compute_min_pair_margin_batch(
                coord.reshape(-1, 3),
                np.tile(6.0 * np.eye(3).reshape(9), (nframes, 1)),
                np.zeros(2 * nframes, dtype=np.int64),
                half,
                n_node=np.full(nframes, 2),
                screened=True,
            )
            np.testing.assert_array_equal(margins >= 1.0, coord[:, 1, 0] >= cutoff)

    def test_frames_without_a_pair_carry_infinity(self) -> None:
        coords, boxes, types = self._frames([1] * 3, seed=7)
        got = compute_min_pair_margin_batch(
            np.stack(coords), boxes, np.stack(types), UNIT_HALF
        )
        np.testing.assert_array_equal(got, np.full(3, np.inf))

    def test_periodic_and_open_frames_mix_in_one_batch(self) -> None:
        """A cell of zeros marks a frame the minimum image does not apply to."""
        coords, boxes, types = self._frames([9] * 11, seed=13)
        assert boxes is not None
        boxes[[2, 5, 6]] = 0.0
        self._assert_matches_single(coords, boxes, types)

    def test_batch_matches_single_under_per_type_half_thresholds(self) -> None:
        half = np.array([0.18, 0.31, 0.46, 0.75, 0.2, 0.2, 0.2, 0.2])
        for clustered in (False, True):
            with self.subTest(clustered=clustered):
                self._assert_matches_single(
                    *self._frames([15] * 19, seed=29, clustered=clustered), half=half
                )

    def test_filler_atoms_leave_the_scan(self) -> None:
        """Padding rows share one position and must not hold up the scan.

        A rectangular batch pads its frames with atoms of a negative type at
        the origin. They carry no distance, and leaving them in the order
        would stall the window, since they never separate.
        """
        coords, boxes, types = self._frames([7] * 12, seed=17)
        padded_coords, padded_types = [], []
        for coord, atype in zip(coords, types, strict=True):
            padded_coords.append(np.concatenate([coord, np.zeros((25, 3))]))
            padded_types.append(np.concatenate([atype, np.full(25, -1)]))
        expected = compute_min_pair_margin_batch(
            np.stack(coords), boxes, np.stack(types), UNIT_HALF
        )
        got = compute_min_pair_margin_batch(
            np.stack(padded_coords), boxes, np.stack(padded_types), UNIT_HALF
        )
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    def test_the_exact_scan_reaches_beyond_the_first_neighbours(self) -> None:
        """Eight intervening x coordinates separate the closest pair in cyclic order."""
        coord = np.zeros((26, 3))
        coord[:2] = [[4.0, 6.0, 0.0], [4.3, 6.0, 0.0]]
        coord[2:10, 0] = np.linspace(4.01, 4.29, 8)
        coord[2:10, 1] = np.arange(8) + 1.0
        coord[2:10, 2] = 2.0
        coord[10:, 0] = np.arange(16) + 6.0
        positions = np.argsort(np.argsort(coord[:, 0]))
        self.assertEqual(positions[1] - positions[0], 9)
        box = np.diag([24.0, 14.0, 14.0]).reshape(1, 9)
        atype = np.zeros((1, len(coord)), dtype=np.int64)
        got = compute_min_pair_margin_batch(coord[None], box, atype, UNIT_HALF)
        np.testing.assert_allclose(got, [0.3], rtol=1e-12, atol=1e-12)

    def test_the_window_closes_on_the_distance_it_has_reached(self) -> None:
        """Two periodic frames on which a loose stopping rule reports too much.

        The first frame ends the scan one window early if the separation the
        window has travelled is taken twice as long as it is. The second needs
        that separation measured in the direction of the order: reading it
        through the periodic image instead lets the window close before the
        pair its other atom would have met.
        """
        edges = (6.7731, 7.9566)
        positions = (
            [
                [0.8561, 5.8872, 4.4824],
                [4.1117, 5.0969, 6.2866],
                [2.0466, 0.3791, 4.5902],
                [2.1129, 4.8734, 4.6289],
                [4.5744, 5.5052, 1.0678],
                [1.2241, 3.5232, 1.1324],
            ],
            [
                [7.6215, 2.5614, 1.8946],
                [6.9715, 6.4405, 7.6013],
                [2.2376, 1.8901, 1.6561],
                [7.7785, 7.3701, 4.1730],
                [2.2114, 4.5956, 4.2626],
                [4.6901, 5.2300, 3.8674],
                [0.3614, 6.0416, 7.4999],
                [0.1976, 4.1174, 2.7984],
            ],
        )
        for edge, coord in zip(edges, positions, strict=True):
            with self.subTest(edge=edge):
                frame = np.array(coord)
                box = np.diag([edge, edge, edge]).reshape(1, 9)
                atype = np.zeros((1, frame.shape[0]), dtype=np.int64)
                expected = compute_min_pair_margin_single(
                    frame, box[0], atype[0], UNIT_HALF
                )
                got = compute_min_pair_margin_batch(
                    frame[np.newaxis], box, atype, UNIT_HALF
                )
                np.testing.assert_allclose(got, [expected], rtol=1e-12, atol=1e-12)

    def test_a_screening_bound_keeps_the_side_of_every_frame(self) -> None:
        """A bounded scan keeps the margin of every frame that fails.

        Bounding the search leaves a frame that clears its window with a
        margin it reaches rather than its minimum, so the value may grow; a
        frame that fails keeps the exact margin, since the bound is then no
        longer the smaller of the two.
        """
        for half in (UNIT_HALF, np.array([0.18, 0.31, 0.46, 0.75, 0.2, 0.2, 0.2, 0.2])):
            with self.subTest(half=half[0]):
                coords, boxes, types = self._frames([16] * 23, seed=11)
                exact = compute_min_pair_margin_batch(
                    np.stack(coords), boxes, np.stack(types), half
                )
                screened = compute_min_pair_margin_batch(
                    np.stack(coords), boxes, np.stack(types), half, screened=True
                )
                self.assertTrue((exact < 1.0).any() and (exact >= 1.0).any())
                np.testing.assert_array_equal(screened < 1.0, exact < 1.0)
                np.testing.assert_allclose(
                    screened[exact < 1.0], exact[exact < 1.0], rtol=1e-12, atol=1e-12
                )
                self.assertTrue((screened >= exact - 1e-12).all())

    def test_sheared_unwrapped_triclinic_matches_bruteforce(self) -> None:
        """Sheared triclinic cells with unwrapped coordinates match explicit image search."""
        rng = np.random.default_rng(101)
        shifts = np.array(list(itertools.product(range(-3, 4), repeat=3)))
        half = np.array([0.25, 0.65, 0.45])
        coords, boxes, types, expected = [], [], [], []
        for frame in range(16):
            base_cell = np.diag(rng.uniform(1.6, 3.5, size=3)) + rng.uniform(
                -0.8, 0.8, size=(3, 3)
            )
            while abs(np.linalg.det(base_cell)) < 1.0:
                base_cell = np.diag(rng.uniform(1.6, 3.5, size=3)) + rng.uniform(
                    -0.8, 0.8, size=(3, 3)
                )
            cell = base_cell
            if frame % 2 == 0:
                shear = np.eye(3)
                shear[1, 0] = rng.integers(-8, 9)
                shear[2, 0] = rng.integers(-8, 9)
                cell = shear @ base_cell
            inv_base = np.linalg.inv(base_cell)
            pos = rng.uniform(-4.0, 4.0, size=(6, 3)) @ cell
            atype = rng.integers(0, 3, size=6)
            best = np.inf
            for i in range(6):
                for j in range(i + 1, 6):
                    diff = pos[j] - pos[i]
                    diff -= np.rint(diff @ inv_base) @ base_cell
                    dmin = np.linalg.norm(diff + shifts @ base_cell, axis=1).min()
                    best = min(best, dmin / (half[atype[i]] + half[atype[j]]))
            coords.append(pos)
            boxes.append(cell.ravel())
            types.append(atype)
            expected.append(best)
        expected_arr = np.asarray(expected)
        single = [
            compute_min_pair_margin_single(c, b, t, half)
            for c, b, t in zip(coords, boxes, types, strict=True)
        ]
        batch = compute_min_pair_margin_batch(
            np.stack(coords), np.stack(boxes), np.stack(types), half
        )
        screened = compute_min_pair_margin_batch(
            np.stack(coords), np.stack(boxes), np.stack(types), half, screened=True
        )
        np.testing.assert_allclose(single, expected_arr, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(batch, expected_arr, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(screened < 1.0, expected_arr < 1.0)
        np.testing.assert_allclose(
            screened[expected_arr < 1.0],
            expected_arr[expected_arr < 1.0],
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertTrue((screened >= expected_arr - 1e-12).all())


class TestPairHalfThresholds(unittest.TestCase):
    """The window each pair carries is the sum of its two half-thresholds."""

    def test_filter_distance_is_a_plain_distance_floor(self) -> None:
        """Every type gets half of the filter distance.

        A pair's threshold is then the filter distance itself and the margin is
        the pair distance divided by it.
        """
        half = pair_half_thresholds(0.5, 3)
        np.testing.assert_allclose(half, 0.25)
        coord = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
        atype = np.array([0, 2])
        margin = compute_min_pair_margin_single(coord, None, atype, half)
        np.testing.assert_allclose(margin, 0.8 / 0.5)

    def test_types_size_each_pair_separately(self) -> None:
        """Two pairs at one distance carry different margins."""
        half = np.array([0.1, 0.4])
        coord = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        close = compute_min_pair_margin_single(coord, None, np.array([1, 1]), half)
        wide = compute_min_pair_margin_single(coord, None, np.array([0, 0]), half)
        np.testing.assert_allclose(close, 1.0 / 0.8)
        np.testing.assert_allclose(wide, 1.0 / 0.2)

    def test_the_minimum_margin_pair_is_not_the_minimum_distance_pair(self) -> None:
        """The closest pair has margin 0.4 / 0.1, above the larger atoms' margin."""
        half = np.array([0.05, 1.0])
        coord = np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 6.0, 0.0, 0.0, 6.4, 0.0, 0.0])
        atype = np.array([1, 1, 0, 0])
        got = compute_min_pair_margin_single(coord, None, atype, half)
        np.testing.assert_allclose(got, 1.5 / 2.0)
        batched = compute_min_pair_margin_batch(
            coord[np.newaxis], None, atype[np.newaxis], half
        )
        np.testing.assert_allclose(batched, [1.5 / 2.0])

    def test_non_positive_distance_is_refused(self) -> None:
        for distance in (0.0, -0.5):
            with self.subTest(distance=distance):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    pair_half_thresholds(distance, 3)
