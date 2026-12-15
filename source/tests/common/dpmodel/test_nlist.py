# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from importlib.util import (
    find_spec,
)

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.utils import (
    build_multiple_neighbor_list,
    build_neighbor_list,
    extend_coord_with_ghosts,
    get_multiple_nlist_key,
    inter2phys,
    nlist_distinguish_types,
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


class TestDPModelFormatNlist(unittest.TestCase):
    def setUp(self) -> None:
        # nloc == 3, nall == 4
        self.nloc = 3
        self.nall = 5
        self.nf, self.nt = 1, 2
        self.coord_ext = np.array(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, -2, 0],
                [2.3, 0, 0],
            ],
            dtype=np.float64,
        ).reshape([1, self.nall * 3])
        # sel = [5, 2]
        self.sel = [5, 2]
        self.expected_nlist = np.array(
            [
                [1, 3, -1, -1, -1, 2, -1],
                [0, -1, -1, -1, -1, 2, -1],
                [0, 1, -1, -1, -1, -1, -1],
            ],
            dtype=int,
        ).reshape([1, self.nloc, sum(self.sel)])
        self.atype_ext = np.array([0, 0, 1, 0, 1], dtype=int).reshape([1, self.nall])
        self.rcut_smth = 0.4
        self.rcut = 2.1

        nf, nloc, nnei = self.expected_nlist.shape
        ds = DescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
        )
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
        )
        type_map = ["foo", "bar"]
        self.md = EnergyModel(ds, ft, type_map=type_map)

    def test_nlist_eq(self) -> None:
        # n_nnei == nnei
        nlist = np.array(
            [
                [1, 3, -1, -1, -1, 2, -1],
                [0, -1, -1, -1, -1, 2, -1],
                [0, 1, -1, -1, -1, -1, -1],
            ],
            dtype=np.int64,
        ).reshape([1, self.nloc, -1])
        nlist1 = self.md.format_nlist(
            self.coord_ext,
            self.atype_ext,
            nlist,
        )
        np.testing.assert_allclose(self.expected_nlist, nlist1)

    def test_nlist_st(self) -> None:
        # n_nnei < nnei
        nlist = np.array(
            [
                [1, 3, -1, 2],
                [0, -1, -1, 2],
                [0, 1, -1, -1],
            ],
            dtype=np.int64,
        ).reshape([1, self.nloc, -1])
        nlist1 = self.md.format_nlist(
            self.coord_ext,
            self.atype_ext,
            nlist,
        )
        np.testing.assert_allclose(self.expected_nlist, nlist1)

    def test_nlist_st_sort(self) -> None:
        """Forced sorting must retain padding when the input is short."""
        nlist = np.array(
            [
                [1, 3, -1, 2],
                [0, -1, -1, 2],
                [0, 1, -1, -1],
            ],
            dtype=np.int64,
        ).reshape([1, self.nloc, -1])
        nlist1 = self.md.format_nlist(
            self.coord_ext,
            self.atype_ext,
            nlist,
            extra_nlist_sort=True,
        )
        np.testing.assert_array_equal(self.expected_nlist, nlist1)

    def test_nlist_st_sort_all_padding(self) -> None:
        """Forced sorting must also widen an entirely padded short list."""
        nlist = np.full((self.nf, self.nloc, 1), -1, dtype=np.int64)
        nlist1 = self.md.format_nlist(
            self.coord_ext,
            self.atype_ext,
            nlist,
            extra_nlist_sort=True,
        )
        np.testing.assert_array_equal(
            np.full_like(self.expected_nlist, -1),
            nlist1,
        )

    def test_nlist_lt(self) -> None:
        # n_nnei > nnei
        nlist = np.array(
            [
                [1, 3, -1, -1, -1, 2, -1, -1, 4],
                [0, -1, 4, -1, -1, 2, -1, 3, -1],
                [0, 1, -1, -1, -1, 4, -1, -1, 3],
            ],
            dtype=np.int64,
        ).reshape([1, self.nloc, -1])
        nlist1 = self.md.format_nlist(
            self.coord_ext,
            self.atype_ext,
            nlist,
        )
        np.testing.assert_allclose(self.expected_nlist, nlist1)

    def test_lower_type_split_matches_early_type_split(self) -> None:
        """Global candidate selection and early type splits must be equivalent.

        The matrix covers same-type truncation, real batch axes, multiple local
        atoms, ghosts, exact distance ties, virtual atoms, the global candidate
        cap, and padded buckets.
        Keeping it on the shared formatting fixture makes the contract visible
        beside the other short/equal/long neighbor-list cases.
        """
        cases = {
            "same_type_nearest": {
                "coord": np.array(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            [1.0, 0.0, 0.0],
                            [1.5, 0.0, 0.0],
                            [2.5, 0.0, 0.0],
                            [2.0, 0.0, 0.0],
                        ]
                    ],
                    dtype=np.float64,
                ),
                "atype": np.array([[0, 0, 0, 0, 1]], dtype=np.int64),
                "nloc": 1,
                "sel": [2, 1],
                "rcut": 3.0,
                "expected": np.array([[[1, 2, 4]]], dtype=np.int64),
            },
            "global_cap_excludes_far_type": {
                "coord": np.array(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            [1.0, 0.0, 0.0],
                            [1.5, 0.0, 0.0],
                            [2.0, 0.0, 0.0],
                            [2.5, 0.0, 0.0],
                        ]
                    ],
                    dtype=np.float64,
                ),
                "atype": np.array([[0, 0, 0, 0, 1]], dtype=np.int64),
                "nloc": 1,
                "sel": [1, 2],
                "rcut": 3.0,
                "expected": np.array([[[1, -1, -1]]], dtype=np.int64),
            },
            "batched_ghost_ties_virtual_padding": {
                "coord": np.array(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            [0.0, 2.0, 0.0],
                            [1.0, 0.0, 0.0],
                            [-1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.5, 0.5, 0.0],
                        ],
                        [
                            [0.0, 0.0, 0.0],
                            [0.0, 2.5, 0.0],
                            [1.2, 0.0, 0.0],
                            [-1.2, 0.0, 0.0],
                            [0.0, 1.1, 0.0],
                            [0.4, 0.4, 0.0],
                        ],
                    ],
                    dtype=np.float64,
                ),
                "atype": np.array(
                    [[0, 1, 0, 0, 1, -1], [0, 1, 0, 0, 1, -1]],
                    dtype=np.int64,
                ),
                "nloc": 2,
                "sel": [3, 2],
                "rcut": 3.0,
                "expected": None,
            },
        }

        for name, case in cases.items():
            with self.subTest(name=name):
                merged = build_neighbor_list(
                    case["coord"],
                    case["atype"],
                    nloc=case["nloc"],
                    rcut=case["rcut"],
                    sel=case["sel"],
                    distinguish_types=False,
                )
                lower_formatted = nlist_distinguish_types(
                    merged, case["atype"], case["sel"]
                )
                early_formatted = build_neighbor_list(
                    case["coord"],
                    case["atype"],
                    nloc=case["nloc"],
                    rcut=case["rcut"],
                    sel=case["sel"],
                    distinguish_types=True,
                )
                reference = _reference_type_neighbor_list(
                    case["coord"],
                    case["atype"],
                    case["nloc"],
                    case["rcut"],
                    case["sel"],
                )

                np.testing.assert_array_equal(lower_formatted, reference)
                np.testing.assert_array_equal(early_formatted, reference)
                if case["expected"] is not None:
                    np.testing.assert_array_equal(reference, case["expected"])
                if name == "batched_ghost_ties_virtual_padding":
                    self.assertTrue(np.any(lower_formatted == -1))


dtype = np.float64


class TestNeighList(unittest.TestCase):
    def setUp(self) -> None:
        self.nf = 3
        self.nloc = 3
        self.ns = 5 * 5 * 3
        self.nall = self.ns * self.nloc
        self.cell = np.array([[1, 0, 0], [0.4, 0.8, 0], [0.1, 0.3, 2.1]], dtype=dtype)
        self.icoord = np.array([[0, 0, 0], [0, 0, 0], [0.5, 0.5, 0.1]], dtype=dtype)
        self.atype = np.array([-1, 0, 1], dtype=np.int32)
        [self.cell, self.icoord, self.atype] = [
            np.expand_dims(ii, 0) for ii in [self.cell, self.icoord, self.atype]
        ]
        self.coord = inter2phys(self.icoord, self.cell).reshape([-1, self.nloc * 3])
        self.cell = self.cell.reshape([-1, 9])
        [self.cell, self.coord, self.atype] = [
            np.tile(ii, [self.nf, 1]) for ii in [self.cell, self.coord, self.atype]
        ]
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

    def test_build_notype(self) -> None:
        ecoord, eatype, mapping = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, self.rcut
        )
        nlist = build_neighbor_list(
            ecoord,
            eatype,
            self.nloc,
            self.rcut,
            sum(self.nsel),
            distinguish_types=False,
        )
        np.testing.assert_allclose(nlist[0], nlist[1])
        nlist_mask = nlist[0] == -1
        nlist_loc = mapping[0][nlist[0]]
        nlist_loc[nlist_mask] = -1
        np.testing.assert_allclose(
            np.sort(nlist_loc, axis=-1),
            np.sort(self.ref_nlist, axis=-1),
        )

    def test_build_type(self) -> None:
        ecoord, eatype, mapping = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, self.rcut
        )
        nlist = build_neighbor_list(
            ecoord,
            eatype,
            self.nloc,
            self.rcut,
            self.nsel,
            distinguish_types=True,
        )
        np.testing.assert_allclose(nlist[0], nlist[1])
        nlist_mask = nlist[0] == -1
        nlist_loc = mapping[0][nlist[0]]
        nlist_loc[nlist_mask] = -1
        for ii in range(2):
            np.testing.assert_allclose(
                np.sort(np.split(nlist_loc, self.nsel, axis=-1)[ii], axis=-1),
                np.sort(np.split(self.ref_nlist, self.nsel, axis=-1)[ii], axis=-1),
            )

    def test_build_multiple_nlist(self) -> None:
        rcuts = [1.01, 2.01]
        nsels = [20, 80]
        ecoord, eatype, mapping = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, max(rcuts)
        )
        nlist1 = build_neighbor_list(
            ecoord,
            eatype,
            self.nloc,
            rcuts[1],
            nsels[1] - 1,
            distinguish_types=False,
        )
        pad = -1 * np.ones([self.nf, self.nloc, 1], dtype=nlist1.dtype)
        nlist2 = np.concatenate([nlist1, pad], axis=-1)
        nlist0 = build_neighbor_list(
            ecoord,
            eatype,
            self.nloc,
            rcuts[0],
            nsels[0],
            distinguish_types=False,
        )
        nlists = build_multiple_neighbor_list(ecoord, nlist1, rcuts, nsels)
        for dd in range(2):
            self.assertEqual(
                nlists[get_multiple_nlist_key(rcuts[dd], nsels[dd])].shape[-1],
                nsels[dd],
            )
        np.testing.assert_allclose(
            nlists[get_multiple_nlist_key(rcuts[0], nsels[0])],
            nlist0,
        )
        np.testing.assert_allclose(
            nlists[get_multiple_nlist_key(rcuts[1], nsels[1])],
            nlist2,
        )

    def test_extend_coord(self) -> None:
        ecoord, eatype, mapping = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, self.rcut
        )
        # expected ncopy x nloc
        self.assertEqual(list(ecoord.shape), [self.nf, self.nall * 3])
        self.assertEqual(list(eatype.shape), [self.nf, self.nall])
        self.assertEqual(list(mapping.shape), [self.nf, self.nall])
        # check the nloc part is identical with original coord
        np.testing.assert_allclose(
            ecoord[:, : self.nloc * 3], self.coord, rtol=self.prec, atol=self.prec
        )
        # check the shift vectors are aligned with grid
        shift_vec = (
            ecoord.reshape([-1, self.ns, self.nloc, 3])
            - self.coord.reshape([-1, self.nloc, 3])[:, None, :, :]
        )
        shift_vec = shift_vec.reshape([-1, self.nall, 3])
        # hack!!! assumes identical cell across frames
        shift_vec = np.matmul(
            shift_vec, np.linalg.inv(self.cell.reshape([self.nf, 3, 3])[0])
        )
        # nf x nall x 3
        shift_vec = np.round(shift_vec)
        # check: identical shift vecs
        np.testing.assert_allclose(
            shift_vec[0], shift_vec[1], rtol=self.prec, atol=self.prec
        )
        # check: shift idx aligned with grid
        mm, cc = np.unique(shift_vec[0][:, 0], return_counts=True)
        np.testing.assert_allclose(
            mm,
            np.array([-2, -1, 0, 1, 2], dtype=dtype),
            rtol=self.prec,
            atol=self.prec,
        )
        np.testing.assert_allclose(
            cc,
            np.array([self.ns * self.nloc // 5] * 5, dtype=np.int32),
            rtol=self.prec,
            atol=self.prec,
        )
        mm, cc = np.unique(shift_vec[1][:, 1], return_counts=True)
        np.testing.assert_allclose(
            mm,
            np.array([-2, -1, 0, 1, 2], dtype=dtype),
            rtol=self.prec,
            atol=self.prec,
        )
        np.testing.assert_allclose(
            cc,
            np.array([self.ns * self.nloc // 5] * 5, dtype=np.int32),
            rtol=self.prec,
            atol=self.prec,
        )
        mm, cc = np.unique(shift_vec[1][:, 2], return_counts=True)
        np.testing.assert_allclose(
            mm,
            np.array([-1, 0, 1], dtype=dtype),
            rtol=self.prec,
            atol=self.prec,
        )
        np.testing.assert_allclose(
            cc,
            np.array([self.ns * self.nloc // 3] * 3, dtype=np.int32),
            rtol=self.prec,
            atol=self.prec,
        )

    @unittest.skipIf(find_spec("jax") is None, "JAX is not installed")
    def test_extend_coord_jax_matches_numpy(self) -> None:
        import jax.numpy as jnp

        ecoord_np, eatype_np, mapping_np = extend_coord_with_ghosts(
            self.coord, self.atype, self.cell, self.rcut
        )
        ecoord_jax, eatype_jax, mapping_jax = extend_coord_with_ghosts(
            jnp.asarray(self.coord),
            jnp.asarray(self.atype),
            jnp.asarray(self.cell),
            self.rcut,
        )

        np.testing.assert_allclose(np.asarray(ecoord_jax), ecoord_np, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(eatype_jax), eatype_np)
        np.testing.assert_array_equal(np.asarray(mapping_jax), mapping_np)


class TestNlistDistinguishTypes(unittest.TestCase):
    def test_matches_reference_and_edge_cases(self) -> None:
        from .case_single_frame_with_nlist import (
            asymmetric_nlist_distinguish_types_cases,
        )

        primary, dynamic = asymmetric_nlist_distinguish_types_cases()
        for nlist, atype, sel, expected in (primary, dynamic):
            got = nlist_distinguish_types(nlist, atype, sel)
            np.testing.assert_array_equal(got, expected)

        # Zero-sized edge cases (nloc=0, nnei=0, nf=0)
        sel = primary[2]
        empty_nloc = nlist_distinguish_types(
            np.empty((2, 0, 6), dtype=np.int64),
            np.empty((2, 0), dtype=np.int64),
            sel,
        )
        self.assertEqual(empty_nloc.shape, (2, 0, sum(sel)))

        empty_nnei = nlist_distinguish_types(
            np.empty((2, 3, 0), dtype=np.int64),
            np.zeros((2, 5), dtype=np.int64),
            [0, 0, 0],
        )
        self.assertEqual(empty_nnei.shape, (2, 3, 0))

        empty_nf = nlist_distinguish_types(
            np.empty((0, 3, 6), dtype=np.int64),
            np.empty((0, 5), dtype=np.int64),
            sel,
        )
        self.assertEqual(empty_nf.shape, (0, 3, sum(sel)))

    def test_large_nall_avoids_quadratic_allocation(self) -> None:
        import tracemalloc
        from unittest.mock import (
            patch,
        )

        # With nloc=512 and nall=65536, tiling (1, nloc, nall) int64 would
        # allocate ~268 MB; direct gather only touches (1, nloc, nnei).
        nloc, nall, nnei = 512, 65536, 6
        atype = (np.arange(nall, dtype=np.int64) % 2)[None, :]
        nlist = np.full((1, nloc, nnei), -1, dtype=np.int64)
        nlist[0, :, 0] = 0
        nlist[0, :, 1] = nall - 1
        nlist[0, :, 2] = 2

        tracemalloc.start()
        try:
            with patch(
                "numpy.tile",
                side_effect=AssertionError("numpy.tile should not be called"),
            ):
                out = nlist_distinguish_types(nlist, atype, [2, 2])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(out.shape, (1, nloc, 4))
        np.testing.assert_array_equal(out[0, 0], np.array([0, 2, nall - 1, -1]))
        # Quadratic tiling would allocate nloc * nall * 8 bytes (~268 MB).
        self.assertLess(peak, nloc * nall)
