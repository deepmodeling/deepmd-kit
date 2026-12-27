# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

import array_api_strict as xp
import numpy as np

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
from deepmd.dpmodel.utils.exclude_mask import (
    PairExcludeMask,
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
