# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

import array_api_strict as xp
import numpy as np

from deepmd.dpmodel.array_api import (
    xp_take_along_axis,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.ener_fitting import (
    EnergyFittingNet,
)
from deepmd.dpmodel.utils.default_neighbor_list import (
    DefaultNeighborList,
)
from deepmd.dpmodel.utils.exclude_mask import (
    PairExcludeMask,
)
from deepmd.dpmodel.utils.nlist import (
    build_neighbor_list,
)

from .utils import (
    ArrayAPITest,
)


def _write_pairtab(path: Path) -> None:
    r = np.linspace(0.5, 4.5, 41)
    lines = ["# r  O-O  O-H  H-H\n"]
    for ri in r:
        lines.append(
            f"{ri:.6f} {2.0 * np.exp(-1.5 * ri):.10f} "
            f"{1.5 * np.exp(-1.3 * ri):.10f} {1.0 * np.exp(-1.8 * ri):.10f}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _write_multispecies_pairtab(path: Path, ntypes: int) -> None:
    """Write a pairwise table with distinct curves for every unordered pair."""
    r = np.linspace(0.5, 4.5, 41)
    ncols = ntypes * (ntypes + 1) // 2
    scales = np.arange(1, ncols + 1, dtype=np.float64)
    lines = [f"# r  {ncols} distinct pair columns\n"]
    for ri in r:
        vals = " ".join(f"{s * np.exp(-1.2 * ri):.10f}" for s in scales)
        lines.append(f"{ri:.6f} {vals}\n")
    path.write_text("".join(lines), encoding="utf-8")


class TestAtomicModelArrayAPI(unittest.TestCase, ArrayAPITest):
    def setUp(self) -> None:
        self.coords_np = np.array(
            [[[0.0, 0.0, 0.0], [1.1, 0.1, 0.0], [0.0, 1.3, 0.2]]],
            dtype=np.float64,
        )
        self.atype_np = np.array([[0, 1, 1]], dtype=np.int64)
        self.nlist_np = np.array(
            [[[1, 2, -1, -1], [0, 2, -1, -1], [0, 1, -1, -1]]],
            dtype=np.int64,
        )

    def test_apply_out_stat_strict_array_api(self) -> None:
        desc = DescrptSeA(
            rcut=4.0, rcut_smth=0.5, sel=[4, 4], neuron=[4], axis_neuron=2, ntypes=2
        )
        fit = EnergyFittingNet(
            ntypes=2,
            dim_descrpt=desc.get_dim_out(),
            neuron=[4],
            mixed_types=False,
            seed=1,
        )
        am = DPAtomicModel(desc, fit, type_map=["O", "H"])
        am.out_bias = np.array([[[1.5], [-2.25]]], dtype=np.float64)

        # Dense 2D (nf, nloc)
        raw_np = np.zeros((1, 3, 1), dtype=np.float64)
        ref_dense = am.apply_out_stat({"energy": raw_np.copy()}, self.atype_np)[
            "energy"
        ]
        got_dense = am.apply_out_stat(
            {"energy": xp.asarray(raw_np)}, xp.asarray(self.atype_np)
        )["energy"]
        self.assert_namespace_equal(got_dense, xp.asarray(raw_np))
        np.testing.assert_allclose(np.asarray(got_dense), ref_dense)

        # Graph 1D (N,)
        atype_1d_np = self.atype_np.reshape(-1)
        raw_1d_np = np.zeros((3, 1), dtype=np.float64)
        ref_graph = am.apply_out_stat({"energy": raw_1d_np.copy()}, atype_1d_np)[
            "energy"
        ]
        got_graph = am.apply_out_stat(
            {"energy": xp.asarray(raw_1d_np)}, xp.asarray(atype_1d_np)
        )["energy"]
        self.assert_namespace_equal(got_graph, xp.asarray(raw_1d_np))
        np.testing.assert_allclose(np.asarray(got_graph), ref_graph)

    def test_pairtab_pairwise_dist_and_zbl_weight_strict_array_api(self) -> None:
        # PairTabAtomicModel._get_pairwise_dist must work under strict Array API.
        masked_nlist_np = np.maximum(self.nlist_np, 0)
        ref_rr = PairTabAtomicModel._get_pairwise_dist(self.coords_np, masked_nlist_np)
        got_rr = PairTabAtomicModel._get_pairwise_dist(
            xp.asarray(self.coords_np), xp.asarray(masked_nlist_np)
        )
        self.assert_namespace_equal(got_rr, xp.asarray(self.coords_np))
        self.assert_dtype_equal(got_rr, xp.asarray(self.coords_np))
        np.testing.assert_allclose(np.asarray(got_rr), ref_rr, rtol=1e-12, atol=1e-12)

        # PairTabAtomicModel.forward_atomic and DPZBLLinearEnergyAtomicModel._compute_weight
        # must both pass under strict Array API (no 2D fancy indexing or mixed int/float where).
        with tempfile.TemporaryDirectory() as td:
            tab_path = Path(td) / "tab.txt"
            _write_pairtab(tab_path)
            pt_am = PairTabAtomicModel(
                str(tab_path), rcut=4.0, sel=4, type_map=["O", "H"]
            )
            ref_pt = pt_am.forward_atomic(self.coords_np, self.atype_np, self.nlist_np)[
                "energy"
            ]
            got_pt = pt_am.forward_atomic(
                xp.asarray(self.coords_np),
                xp.asarray(self.atype_np),
                xp.asarray(self.nlist_np),
            )["energy"]
            self.assert_namespace_equal(got_pt, xp.asarray(self.coords_np))
            self.assert_dtype_equal(got_pt, xp.asarray(self.coords_np))
            np.testing.assert_allclose(
                np.asarray(got_pt), ref_pt, rtol=1e-12, atol=1e-12
            )
            desc = DescrptDPA1(
                rcut=4.0,
                rcut_smth=0.5,
                sel=4,
                neuron=[4],
                axis_neuron=2,
                ntypes=2,
                attn_layer=0,
            )
            fit = EnergyFittingNet(
                ntypes=2,
                dim_descrpt=desc.get_dim_out(),
                neuron=[4],
                mixed_types=True,
                seed=2,
            )
            dp_am = DPAtomicModel(desc, fit, type_map=["O", "H"])
            zbl_am = DPZBLLinearEnergyAtomicModel(
                dp_am,
                pt_am,
                sw_rmin=0.9,
                sw_rmax=1.6,
                type_map=["O", "H"],
                smin_alpha=0.1,
            )

            ref_w = zbl_am._compute_weight(
                self.coords_np, self.atype_np, [self.nlist_np, self.nlist_np]
            )
            got_w = zbl_am._compute_weight(
                xp.asarray(self.coords_np),
                xp.asarray(self.atype_np),
                [xp.asarray(self.nlist_np), xp.asarray(self.nlist_np)],
            )
            for gw, rw in zip(got_w, ref_w, strict=True):
                self.assert_namespace_equal(gw, xp.asarray(self.coords_np))
                self.assert_dtype_equal(gw, xp.asarray(self.coords_np))
                np.testing.assert_allclose(np.asarray(gw), rw, rtol=1e-12, atol=1e-12)

    def test_linear_atomic_model_mapping_strict_array_api(self) -> None:
        # Use two PairTabAtomicModels (mixed_types=True, fully Array-API compliant),
        # with the second having a reversed type_map to exercise mapping_list remapping.
        with tempfile.TemporaryDirectory() as td:
            tab_path = Path(td) / "tab.txt"
            _write_pairtab(tab_path)
            m1 = PairTabAtomicModel(str(tab_path), rcut=4.0, sel=4, type_map=["O", "H"])
            m2 = PairTabAtomicModel(str(tab_path), rcut=4.0, sel=4, type_map=["H", "O"])

            lin = LinearEnergyAtomicModel(
                models=[m1, m2], type_map=["O", "H"], weights=[0.6, 0.4]
            )
            ref = lin.forward_atomic(self.coords_np, self.atype_np, self.nlist_np)[
                "energy"
            ]
            got = lin.forward_atomic(
                xp.asarray(self.coords_np),
                xp.asarray(self.atype_np),
                xp.asarray(self.nlist_np),
            )["energy"]
            self.assert_namespace_equal(got, xp.asarray(self.coords_np))
            self.assert_dtype_equal(got, xp.asarray(self.coords_np))
            np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-12, atol=1e-12)

    def test_pair_exclude_mask_strict_array_api(self) -> None:
        pm = PairExcludeMask(ntypes=2, exclude_types=[(1, 1)])
        ref = pm.build_type_exclude_mask(self.nlist_np, self.atype_np)
        got = pm.build_type_exclude_mask(
            xp.asarray(self.nlist_np), xp.asarray(self.atype_np)
        )
        self.assert_namespace_equal(got, xp.asarray(self.nlist_np))
        np.testing.assert_array_equal(np.asarray(got), ref)
        # Padding slots (-1) must remain unmasked (1), while (1, 1) pairs are excluded (0).
        expected = np.array(
            [[[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1]]], dtype=np.int32
        )
        np.testing.assert_array_equal(np.asarray(got), expected)

    def test_pair_exclude_mask_virtual_first_atom_dense_nlist(self) -> None:
        # Negative atom types denote virtual atoms. With two species (O=0, H=1)
        # and a virtual first atom of type -3, padding lookup indices must be
        # normalized to the reserved sentinel before gathering.
        pm = PairExcludeMask(ntypes=2, exclude_types=[(0, 0)])
        coords_np = np.array(
            [
                [
                    [0.0, 0.0, 0.0],  # atom 0: virtual (type -3)
                    [0.0, 0.0, 0.0],  # atom 1: O (type 0)
                    [1.0, 0.0, 0.0],  # atom 2: O (type 0), d(1,2)=1.0
                    [0.0, 1.2, 0.0],  # atom 3: H (type 1), d(1,3)=1.2, d(2,3)~1.562
                ]
            ],
            dtype=np.float64,
        )
        atype_np = np.array([[-3, 0, 0, 1]], dtype=np.int64)

        # Exercise the public dense neighbor-list builder directly.
        nlist_unfiltered = build_neighbor_list(
            coords_np,
            atype_np,
            nloc=4,
            rcut=3.0,
            sel=4,
            distinguish_types=False,
        )
        nlist_dense = build_neighbor_list(
            coords_np,
            atype_np,
            nloc=4,
            rcut=3.0,
            sel=4,
            distinguish_types=False,
            pair_excl=pm,
        )
        # Virtual atom 0 keeps all -1 padding; excluded O-O pairs (1<->2)
        # disappear while allowed O-H neighbors (atom 3 for O, atoms 1 & 2 for H) remain.
        expected_nlist = np.array(
            [
                [
                    [-1, -1, -1, -1],  # virtual atom 0
                    [-1, 3, -1, -1],  # O(1): O(2) excluded, H(3) kept
                    [-1, 3, -1, -1],  # O(2): O(1) excluded, H(3) kept
                    [1, 2, -1, -1],  # H(3): both O(1) and O(2) kept
                ]
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(nlist_dense, expected_nlist)

        # Also exercise DefaultNeighborList.build on the dense small-system path.
        _, _, nlist_default, _ = DefaultNeighborList().build(
            coords_np, atype_np, box=None, rcut=3.0, sel=[4], pair_excl=pm
        )
        np.testing.assert_array_equal(nlist_default, expected_nlist)

        # Direct PairExcludeMask check under both NumPy and strict Array API
        # (including int8 types and negative virtual types like -3 and -4).
        ref_mask = pm.build_type_exclude_mask(nlist_unfiltered, atype_np)
        got_mask = pm.build_type_exclude_mask(
            xp.asarray(nlist_unfiltered), xp.asarray(atype_np)
        )
        got_mask_i8 = pm.build_type_exclude_mask(
            xp.asarray(nlist_unfiltered),
            xp.asarray(atype_np.astype(np.int8)),
        )
        self.assert_namespace_equal(got_mask, xp.asarray(nlist_unfiltered))
        self.assert_namespace_equal(got_mask_i8, xp.asarray(nlist_unfiltered))
        expected_mask = np.array(
            [
                [
                    [1, 1, 1, 1],
                    [0, 1, 1, 1],
                    [0, 1, 1, 1],
                    [1, 1, 1, 1],
                ]
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(ref_mask, expected_mask)
        np.testing.assert_array_equal(np.asarray(got_mask), expected_mask)
        np.testing.assert_array_equal(np.asarray(got_mask_i8), expected_mask)

    def test_pairtab_narrow_int_types_no_overflow(self) -> None:
        # With 12 species, int8 types (11, 0) produce 11 * 12 + 0 = 132 which
        # wraps to -124 (selecting pair (1, 8)) unless widened before flattening.
        ntypes = 12
        type_map = [f"T{i}" for i in range(ntypes)]
        coords_np = np.array(
            [
                [
                    [0.0, 0.0, 0.0],  # atom 0: type 11
                    [1.2, 0.0, 0.0],  # atom 1: type 0 (pair (11, 0) -> idx 132)
                    [0.0, 1.5, 0.0],  # atom 2: type 11 (pair (11, 11) -> idx 143)
                ]
            ],
            dtype=np.float64,
        )
        atype_i64 = np.array([[11, 0, 11]], dtype=np.int64)
        atype_i8 = atype_i64.astype(np.int8)
        nlist_np = np.array(
            [[[1, 2, -1], [0, -1, -1], [0, -1, -1]]],
            dtype=np.int64,
        )

        with tempfile.TemporaryDirectory() as td:
            tab_path = Path(td) / "tab12.txt"
            _write_multispecies_pairtab(tab_path, ntypes)
            pt_am = PairTabAtomicModel(
                str(tab_path), rcut=4.0, sel=3, type_map=type_map
            )

            ref_i64 = pt_am.forward_atomic(coords_np, atype_i64, nlist_np)["energy"]
            got_np_i8 = pt_am.forward_atomic(coords_np, atype_i8, nlist_np)["energy"]
            got_xp_i64 = pt_am.forward_atomic(
                xp.asarray(coords_np),
                xp.asarray(atype_i64),
                xp.asarray(nlist_np),
            )["energy"]
            got_xp_i8 = pt_am.forward_atomic(
                xp.asarray(coords_np),
                xp.asarray(atype_i8),
                xp.asarray(nlist_np),
            )["energy"]

            # Sanity-check that pair (11, 0) (scale=12) and the wrapped-target
            # pair (1, 8) (scale=20) actually have distinct energies so a
            # regression would be caught immediately.
            e_pair_11_0 = 0.5 * 12.0 * np.exp(-1.2 * 1.2)
            e_pair_1_8 = 0.5 * 20.0 * np.exp(-1.2 * 1.2)
            assert abs(e_pair_11_0 - e_pair_1_8) > 0.5
            np.testing.assert_allclose(
                ref_i64[0, 1, 0], e_pair_11_0, rtol=1e-4, atol=1e-4
            )

            self.assert_namespace_equal(got_xp_i8, xp.asarray(coords_np))
            self.assert_dtype_equal(got_xp_i8, xp.asarray(coords_np))
            np.testing.assert_allclose(got_np_i8, ref_i64, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                np.asarray(got_xp_i64), ref_i64, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                np.asarray(got_xp_i8), ref_i64, rtol=1e-12, atol=1e-12
            )

    def test_pre_2024_12_take_along_axis_narrow_nlist_no_overflow(self) -> None:
        # In the pre-2024.12 xp_take_along_axis fallback, flattening 50 atoms
        # across 3 coordinate components gives offsets 0, 50, 100. With an int8
        # neighbor index of 40, 100 + 40 = 140 wraps to -116 (pointing into
        # atom 34's x-coordinate) unless indices are widened before computing
        # offsets.
        coords_np = np.zeros((1, 50, 3), dtype=np.float64)
        coords_np[0, 40] = [1.0, 0.0, 0.0]  # true neighbor at distance 1.0
        coords_np[0, 34] = [2.0, 0.0, 0.0]  # wrapped slot -> (1, 0, 2), dist sqrt(5)
        atype_np = np.zeros((1, 50), dtype=np.int64)
        nlist_i64 = np.full((1, 1, 2), -1, dtype=np.int64)
        nlist_i64[0, 0, 0] = 40
        nlist_i8 = nlist_i64.astype(np.int8)

        with tempfile.TemporaryDirectory() as td:
            tab_path = Path(td) / "tab_narrow_nlist.txt"
            _write_pairtab(tab_path)
            pt_am = PairTabAtomicModel(
                str(tab_path), rcut=4.0, sel=2, type_map=["O", "H"]
            )
            ref_i64 = pt_am.forward_atomic(coords_np, atype_np, nlist_i64)["energy"]

            # Sanity-check that true distance 1.0 and wrapped distance sqrt(5)
            # yield distinct, nonzero energies so a regression is caught.
            e_true = 0.5 * 2.0 * np.exp(-1.5 * 1.0)
            e_wrapped = 0.5 * 2.0 * np.exp(-1.5 * np.sqrt(5.0))
            assert abs(e_true - e_wrapped) > 0.1
            np.testing.assert_allclose(ref_i64[0, 0, 0], e_true, rtol=1e-4, atol=1e-4)

            prev_api_version = xp.__array_api_version__
            xp.set_array_api_strict_flags(api_version="2023.12")
            try:
                self.assertEqual(xp.__array_api_version__, "2023.12")

                coords_xp = xp.asarray(coords_np)
                atype_xp = xp.asarray(atype_np)
                nlist_xp_i64 = xp.asarray(nlist_i64)
                nlist_xp_i8 = xp.asarray(nlist_i8)

                # Direct xp_take_along_axis check on the pre-2024.12 fallback.
                idx_i8 = xp.full((1, 1, 3), 40, dtype=xp.int8)
                gathered_i8 = xp_take_along_axis(coords_xp, idx_i8, axis=1)
                np.testing.assert_allclose(
                    np.asarray(gathered_i8),
                    np.array([[[1.0, 0.0, 0.0]]]),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # PairTabAtomicModel.forward_atomic with int8 vs int64 nlist.
                got_i64 = pt_am.forward_atomic(coords_xp, atype_xp, nlist_xp_i64)[
                    "energy"
                ]
                got_i8 = pt_am.forward_atomic(coords_xp, atype_xp, nlist_xp_i8)[
                    "energy"
                ]
                self.assert_namespace_equal(got_i8, coords_xp)
                self.assert_dtype_equal(got_i8, coords_xp)
                np.testing.assert_allclose(
                    np.asarray(got_i64), ref_i64, rtol=1e-12, atol=1e-12
                )
                np.testing.assert_allclose(
                    np.asarray(got_i8), ref_i64, rtol=1e-12, atol=1e-12
                )

                # Also check batched PairExcludeMask gather with narrow nlist
                # (3 frames x 50 atoms: frame 2 offset 100 + 40 = 140).
                pm = PairExcludeMask(ntypes=2, exclude_types=[(0, 1)])
                batched_atype = np.zeros((3, 50), dtype=np.int64)
                batched_atype[2, 40] = 1  # excluded (0, 1) pair on frame 2
                batched_atype[0, 34] = 0  # wrapped target would stay unmasked
                batched_nlist_i64 = np.full((3, 1, 2), -1, dtype=np.int64)
                batched_nlist_i64[:, 0, 0] = 40
                ref_mask = pm.build_type_exclude_mask(batched_nlist_i64, batched_atype)
                got_mask_i8 = pm.build_type_exclude_mask(
                    xp.asarray(batched_nlist_i64.astype(np.int8)),
                    xp.asarray(batched_atype),
                )
                np.testing.assert_array_equal(np.asarray(got_mask_i8), ref_mask)
                self.assertEqual(int(np.asarray(got_mask_i8)[2, 0, 0]), 0)
            finally:
                xp.set_array_api_strict_flags(api_version=prev_api_version)
