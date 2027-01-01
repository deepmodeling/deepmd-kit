# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.model.dp_zbl_model import DPZBLModel as DPZBLModelDP
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ..common import (
    INSTALLED_JAX,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    SKIP_FLAG,
    CommonTest,
    parameterized_cases,
)
from .common import (
    ModelStatTest,
    ModelTest,
    OutputStatTest,
    _torch_sample,
    _water_inputs,
)

if INSTALLED_PT:
    from deepmd.pt.model.model import get_model as get_model_pt
    from deepmd.pt.model.model.dp_zbl_model import DPZBLModel as DPZBLModelPT
    from deepmd.pt.utils.utils import to_numpy_array as torch_to_numpy
    from deepmd.pt_expt.runtime.tensor import to_torch_tensor as numpy_to_torch
else:
    DPZBLModelPT = None
if INSTALLED_JAX:
    from deepmd.jax.model.dp_zbl_model import DPZBLModel as DPZBLModelJAX
    from deepmd.jax.model.model import get_model as get_model_jax
else:
    DPZBLModelJAX = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import to_torch_array as pt_expt_numpy_to_torch
    from deepmd.pt_expt.model import DPZBLModel as DPZBLModelPTExpt
else:
    DPZBLModelPTExpt = None
from deepmd.utils.argcheck import (
    model_args,
)

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


ZBL_MODEL_EXCLUSION_CURATED_CASES = (
    ([], []),
    ([], [1]),
    ([[0, 1]], []),
    ([[0, 1]], [1]),
)

ZBL_MODEL_STAT_CURATED_CASES = (
    (([], []),),
    (([[0, 1]], [1]),),
)


@parameterized_cases(*ZBL_MODEL_EXCLUSION_CURATED_CASES)
class TestEner(CommonTest, ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type_map": ["O", "H", "B"],
            "use_srtab": f"{TESTS_DIR}/pt/water/data/zbl_tab_potential/H2O_tab_potential.txt",
            "smin_alpha": 0.1,
            "sw_rmin": 0.2,
            "sw_rmax": 4.0,
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
            "descriptor": {
                "type": "se_atten",
                "sel": 40,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [3, 6],
                "axis_neuron": 2,
                "attn": 8,
                "attn_layer": 2,
                "attn_dotr": True,
                "attn_mask": False,
                "activation_function": "tanh",
                "scaling_factor": 1.0,
                "normalize": False,
                "temperature": 1.0,
                "set_davg_zero": True,
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [5, 5],
                "resnet_dt": True,
                "seed": 1,
            },
        }

    dp_class = DPZBLModelDP
    pt_class = DPZBLModelPT
    pt_expt_class = DPZBLModelPTExpt
    jax_class = DPZBLModelJAX
    args = model_args()

    def get_reference_backend(self):
        """Get the reference backend.

        We need a reference backend that can reproduce forces.
        """
        if not self.skip_pt:
            return self.RefBackend.PT
        if not self.skip_tf:
            return self.RefBackend.TF
        if not self.skip_pt_expt and self.pt_expt_class is not None:
            return self.RefBackend.PT_EXPT
        if not self.skip_jax:
            return self.RefBackend.JAX
        if not self.skip_dp:
            return self.RefBackend.DP
        raise ValueError("No available reference")

    @property
    def skip_tf(self) -> bool:
        return True

    @property
    def skip_jax(self) -> bool:
        return not INSTALLED_JAX

    def pass_data_to_cls(self, cls, data) -> Any:
        """Pass data to the class."""
        data = data.copy()
        if cls is DPZBLModelDP:
            return get_model_dp(data)
        elif cls is DPZBLModelPT:
            return get_model_pt(data)
        elif cls is DPZBLModelPTExpt:
            dp_model = get_model_dp(data)
            return DPZBLModelPTExpt.deserialize(dp_model.serialize())
        elif cls is DPZBLModelJAX:
            return get_model_jax(data)
        return cls(**data, **self.additional_data)

    def setUp(self) -> None:
        CommonTest.setUp(self)

        self.ntypes = 2
        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                00.25,
                3.32,
                1.68,
                3.36,
                3.00,
                1.81,
                3.51,
                2.51,
                2.60,
                4.27,
                3.22,
                1.56,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32).reshape(1, -1)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, 9)
        self.natoms = np.array([6, 6, 2, 4], dtype=np.int32)

        # TF requires the atype to be sort
        idx_map = np.argsort(self.atype.ravel())
        self.atype = self.atype[:, idx_map]
        self.coords = self.coords[:, idx_map]

    def build_tf(self, obj: Any, suffix: str) -> tuple[list, dict]:
        return self.build_tf_model(
            obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
            suffix,
        )

    def eval_dp(self, dp_obj: Any) -> Any:
        return self.eval_dp_model(
            dp_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def eval_pt(self, pt_obj: Any) -> Any:
        return self.eval_pt_model(
            pt_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        return self.eval_pt_expt_model(
            pt_expt_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def eval_jax(self, jax_obj: Any) -> Any:
        return self.eval_jax_model(
            jax_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        # shape not matched. ravel...
        if backend is self.RefBackend.TF:
            return (ret[0].ravel(), ret[1].ravel(), ret[2].ravel(), ret[3].ravel())
        elif backend is self.RefBackend.DP:
            return (
                ret["energy"].ravel(),
                ret["atom_energy"].ravel(),
                SKIP_FLAG,
                SKIP_FLAG,
            )
        elif backend in {
            self.RefBackend.PT,
            self.RefBackend.PT_EXPT,
            self.RefBackend.JAX,
        }:
            return (
                ret["energy"].ravel(),
                ret["atom_energy"].ravel(),
                ret["force"].ravel(),
                ret["virial"].ravel(),
            )
        raise ValueError(f"Unknown backend: {backend}")


@unittest.skipUnless(INSTALLED_PT and INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestZBLEnerModelAPIs(OutputStatTest, unittest.TestCase):
    """Test consistency of model-level APIs between pt and dpmodel backends.

    Both models are constructed from the same serialized weights
    (dpmodel -> serialize -> pt deserialize) so that numerical outputs
    can be compared directly.

    DPZBLModel is a linear combination model (DP + ZBL) and does NOT
    support get_descriptor() or get_fitting_net() at the top level.
    """

    def setUp(self) -> None:
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H", "B"],
                "use_srtab": f"{TESTS_DIR}/pt/water/data/zbl_tab_potential/H2O_tab_potential.txt",
                "smin_alpha": 0.1,
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "descriptor": {
                    "type": "se_atten",
                    "sel": 40,
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [3, 6],
                    "axis_neuron": 2,
                    "attn": 8,
                    "attn_layer": 2,
                    "attn_dotr": True,
                    "attn_mask": False,
                    "activation_function": "tanh",
                    "scaling_factor": 1.0,
                    "normalize": False,
                    "temperature": 1.0,
                    "set_davg_zero": True,
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                },
            },
            trim_pattern="_*",
        )
        # Build dpmodel first, then deserialize into pt/pt_expt to share weights
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.pt_model = DPZBLModelPT.deserialize(serialized)
        self.pt_expt_model = DPZBLModelPTExpt.deserialize(serialized)

        # Coords / atype / box
        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                00.25,
                3.32,
                1.68,
                3.36,
                3.00,
                1.81,
                3.51,
                2.51,
                2.60,
                4.27,
                3.22,
                1.56,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32).reshape(1, -1)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, 9)

        # Build extended coords + nlist for lower-level calls
        rcut = self.dp_model.get_rcut()
        sel = self.dp_model.get_sel()
        nframes, nloc = self.atype.shape[:2]
        coord_normalized = normalize_coord(
            self.coords.reshape(nframes, nloc, 3),
            self.box.reshape(nframes, 3, 3),
        )
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized, self.atype, self.box, rcut
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            nloc,
            rcut,
            sel,
            distinguish_types=False,
        )
        self.extended_coord = extended_coord.reshape(nframes, -1, 3)
        self.extended_atype = extended_atype
        self.mapping = mapping
        self.nlist = nlist

    def test_model_metadata(self) -> None:
        self.assertEqual(self.dp_model.get_rcut(), self.pt_model.get_rcut())
        self.assertEqual(self.dp_model.get_type_map(), self.pt_model.get_type_map())
        self.assertEqual(self.dp_model.get_type_map(), ["O", "H", "B"])
        self.assertEqual(self.dp_model.get_sel(), self.pt_model.get_sel())
        self.assertEqual(self.dp_model.get_nsel(), self.pt_model.get_nsel())
        self.assertEqual(self.dp_model.get_nnei(), self.pt_model.get_nnei())
        self.assertEqual(self.dp_model.mixed_types(), self.pt_model.mixed_types())
        # DPZBLModel (LinearEnergyAtomicModel) always uses mixed types
        self.assertTrue(self.dp_model.mixed_types())
        self.assertEqual(
            self.dp_model.has_message_passing(),
            self.pt_model.has_message_passing(),
        )
        self.assertFalse(self.dp_model.has_message_passing())
        self.assertEqual(
            self.dp_model.need_sorted_nlist_for_lower(),
            self.pt_model.need_sorted_nlist_for_lower(),
        )
        self.assertEqual(self.dp_model.get_dim_fparam(), self.pt_model.get_dim_fparam())
        self.assertEqual(self.dp_model.get_dim_fparam(), 0)
        self.assertEqual(self.dp_model.get_dim_aparam(), self.pt_model.get_dim_aparam())
        self.assertEqual(self.dp_model.get_dim_aparam(), 0)
        self.assertEqual(self.dp_model.get_sel_type(), self.pt_model.get_sel_type())
        self.assertEqual(self.dp_model.is_aparam_nall(), self.pt_model.is_aparam_nall())
        self.assertFalse(self.dp_model.is_aparam_nall())
        self.assertEqual(self.dp_model.get_ntypes(), self.pt_model.get_ntypes())
        self.assertEqual(self.dp_model.get_ntypes(), 3)

    def test_output_bias(self) -> None:
        dp_bias = to_numpy_array(self.dp_model.get_out_bias())
        pt_bias = torch_to_numpy(self.pt_model.get_out_bias())
        np.testing.assert_allclose(dp_bias, pt_bias, rtol=1e-10, atol=1e-10)
        # Verify shape: ntypes=3 for ZBL model
        self.assertEqual(dp_bias.shape[1], 3)
        self.assertGreater(dp_bias.shape[0], 0)

        new_bias = dp_bias + 1.0
        # dp
        self.dp_model.set_out_bias(new_bias)
        np.testing.assert_allclose(
            to_numpy_array(self.dp_model.get_out_bias()),
            new_bias,
            rtol=1e-10,
            atol=1e-10,
        )
        # pt
        self.pt_model.set_out_bias(numpy_to_torch(new_bias))
        np.testing.assert_allclose(
            torch_to_numpy(self.pt_model.get_out_bias()),
            new_bias,
            rtol=1e-10,
            atol=1e-10,
        )

    def test_set_case_embd(self) -> None:
        """set_case_embd should produce consistent results across backends.

        Also verifies that different case indices produce different outputs,
        confirming the embedding is actually used.
        """
        from deepmd.utils.argcheck import (
            model_args,
        )

        # Build a model with dim_case_embd > 0
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H", "B"],
                "use_srtab": f"{TESTS_DIR}/pt/water/data/zbl_tab_potential/H2O_tab_potential.txt",
                "smin_alpha": 0.1,
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "descriptor": {
                    "type": "se_atten",
                    "sel": 40,
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [3, 6],
                    "axis_neuron": 2,
                    "attn": 8,
                    "attn_layer": 2,
                    "attn_dotr": True,
                    "attn_mask": False,
                    "activation_function": "tanh",
                    "scaling_factor": 1.0,
                    "normalize": False,
                    "temperature": 1.0,
                    "set_davg_zero": True,
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                    "dim_case_embd": 3,
                },
            },
            trim_pattern="_*",
        )
        dp_model = get_model_dp(data)
        serialized = dp_model.serialize()
        pt_model = DPZBLModelPT.deserialize(serialized)
        pe_model = DPZBLModelPTExpt.deserialize(serialized)

        def _eval(case_idx):
            dp_model.set_case_embd(case_idx)
            pt_model.set_case_embd(case_idx)
            pe_model.set_case_embd(case_idx)
            dp_ret = dp_model(self.coords, self.atype, box=self.box)
            pt_ret = {
                k: torch_to_numpy(v)
                for k, v in pt_model(
                    numpy_to_torch(self.coords),
                    numpy_to_torch(self.atype),
                    box=numpy_to_torch(self.box),
                ).items()
            }
            coord_t = pt_expt_numpy_to_torch(self.coords)
            coord_t.requires_grad_(True)
            pe_ret = {
                k: v.detach().cpu().numpy()
                for k, v in pe_model(
                    coord_t,
                    pt_expt_numpy_to_torch(self.atype),
                    box=pt_expt_numpy_to_torch(self.box),
                ).items()
            }
            return dp_ret, pt_ret, pe_ret

        dp0, pt0, pe0 = _eval(0)
        dp1, pt1, pe1 = _eval(1)

        # Cross-backend consistency for each case index
        for key in ("energy", "atom_energy"):
            np.testing.assert_allclose(
                dp0[key],
                pt0[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"case 0: dp vs pt mismatch in {key}",
            )
            np.testing.assert_allclose(
                dp0[key],
                pe0[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"case 0: dp vs pt_expt mismatch in {key}",
            )
            np.testing.assert_allclose(
                dp1[key],
                pt1[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"case 1: dp vs pt mismatch in {key}",
            )
            np.testing.assert_allclose(
                dp1[key],
                pe1[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"case 1: dp vs pt_expt mismatch in {key}",
            )
        # Different case indices should produce different outputs
        self.assertFalse(
            np.allclose(dp0["energy"], dp1["energy"]),
            "set_case_embd(0) and set_case_embd(1) produced the same energy",
        )

    def test_atomic_output_def(self) -> None:
        """atomic_output_def should return the same keys and shapes on dp and pt."""
        dp_def = self.dp_model.atomic_output_def()
        pt_def = self.pt_model.atomic_output_def()
        self.assertEqual(set(dp_def.keys()), set(pt_def.keys()))
        for key in dp_def.keys():
            self.assertEqual(dp_def[key].shape, pt_def[key].shape)

    def test_format_nlist(self) -> None:
        """format_nlist should produce the same result on dp and pt."""
        dp_nlist = self.dp_model.format_nlist(
            self.extended_coord,
            self.extended_atype,
            self.nlist,
        )
        pt_nlist = torch_to_numpy(
            self.pt_model.format_nlist(
                numpy_to_torch(self.extended_coord),
                numpy_to_torch(self.extended_atype),
                numpy_to_torch(self.nlist),
            )
        )
        np.testing.assert_equal(dp_nlist, pt_nlist)

    def test_forward_common_atomic(self) -> None:
        """forward_common_atomic should produce consistent results on dp and pt.

        Compares at the atomic_model level, where both backends define this method.
        DPZBLModel has no aparam, so we don't pass aparam here.
        """
        dp_ret = self.dp_model.atomic_model.forward_common_atomic(
            self.extended_coord,
            self.extended_atype,
            self.nlist,
            mapping=self.mapping,
        )
        pt_ret = self.pt_model.atomic_model.forward_common_atomic(
            numpy_to_torch(self.extended_coord),
            numpy_to_torch(self.extended_atype),
            numpy_to_torch(self.nlist),
            mapping=numpy_to_torch(self.mapping),
        )
        # Compare the common keys
        common_keys = set(dp_ret.keys()) & set(pt_ret.keys())
        self.assertTrue(len(common_keys) > 0)
        for key in common_keys:
            if dp_ret[key] is not None and pt_ret[key] is not None:
                np.testing.assert_allclose(
                    dp_ret[key],
                    torch_to_numpy(pt_ret[key]),
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"Mismatch in forward_common_atomic key '{key}'",
                )

    def test_update_sel(self) -> None:
        """update_sel should return the same result on dp and pt."""
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.model.base_model import (
            BaseModel,
        )
        from deepmd.pt.model.model.dp_model import DPModelCommon as DPModelCommonPT

        mock_min_nbor_dist = 0.5
        mock_sel = [30]
        local_jdata = {
            "type_map": ["O", "H", "B"],
            "use_srtab": f"{TESTS_DIR}/pt/water/data/zbl_tab_potential/H2O_tab_potential.txt",
            "smin_alpha": 0.1,
            "sw_rmin": 0.2,
            "sw_rmax": 4.0,
            "descriptor": {
                "type": "se_atten",
                "sel": "auto",
                "rcut_smth": 0.5,
                "rcut": 4.0,
            },
            "fitting_net": {
                "neuron": [5, 5],
            },
        }
        type_map = ["O", "H", "B"]

        with patch(
            "deepmd.dpmodel.neighbor.update_sel.UpdateSel.get_nbor_stat",
            return_value=(mock_min_nbor_dist, mock_sel),
        ):
            dp_result, dp_min_dist = BaseModel.update_sel(None, type_map, local_jdata)

        with patch(
            "deepmd.pt.utils.update_sel.UpdateSel.get_nbor_stat",
            return_value=(mock_min_nbor_dist, mock_sel),
        ):
            pt_result, pt_min_dist = DPModelCommonPT.update_sel(
                None, type_map, local_jdata
            )

        self.assertEqual(dp_result, pt_result)
        self.assertEqual(dp_min_dist, pt_min_dist)
        # Verify sel was actually updated (not still "auto")
        self.assertNotEqual(dp_result["descriptor"]["sel"], "auto")


@parameterized_cases(*ZBL_MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT and INSTALLED_PT_EXPT, "PT and PT_EXPT are required")
class TestZBLComputeOrLoadStat(ModelStatTest, unittest.TestCase):
    """Test that compute_or_load_stat produces identical statistics on dp, pt, and pt_expt.

    Covers descriptor stats (dstd) and output bias for DPZBLModel.
    Parameterized over exclusion types only (no fparam — LinearEnergyAtomicModel
    does not expose fitting_net for param stats).
    """

    def setUp(self) -> None:
        ((pair_exclude_types, atom_exclude_types),) = self.param
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H", "B"],
                "use_srtab": f"{TESTS_DIR}/pt/water/data/zbl_tab_potential/H2O_tab_potential.txt",
                "smin_alpha": 0.1,
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "pair_exclude_types": pair_exclude_types,
                "atom_exclude_types": atom_exclude_types,
                "descriptor": {
                    "type": "se_atten",
                    "sel": 40,
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [3, 6],
                    "axis_neuron": 2,
                    "attn": 8,
                    "attn_layer": 2,
                    "attn_dotr": True,
                    "attn_mask": False,
                    "activation_function": "tanh",
                    "scaling_factor": 1.0,
                    "normalize": False,
                    "temperature": 1.0,
                    "set_davg_zero": True,
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                },
            },
            trim_pattern="_*",
        )

        self._build_models(data, DPZBLModelPT, DPZBLModelPTExpt)

        self.coords, self.atype, self.box = _water_inputs()

        natoms = 6
        nframes = 3
        rng = np.random.default_rng(42)
        coords_stat = rng.normal(size=(nframes, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        atype_stat = np.array([[0, 0, 1, 1, 1, 1]] * nframes, dtype=np.int32)
        box_stat = np.tile(
            np.eye(3, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(1, 3, 3) * 13.0,
            (nframes, 1, 1),
        )
        natoms_stat = np.array(
            [[natoms, natoms, 2, 4, 0]] * nframes, dtype=np.int32
        )  # 3 types: O=2, H=4, B=0
        energy_stat = rng.normal(size=(nframes, 1)).astype(GLOBAL_NP_FLOAT_PRECISION)

        # dp / pt_expt sample (numpy)
        np_sample = {
            "coord": coords_stat,
            "atype": atype_stat,
            "atype_ext": atype_stat,
            "box": box_stat,
            "natoms": natoms_stat,
            "energy": energy_stat,
            "find_energy": np.float32(1.0),
        }
        self.np_sample = np_sample
        self.pt_sample = _torch_sample(np_sample)

    def _eval_dp(self) -> dict:
        return self.dp_model(self.coords, self.atype, box=self.box)

    def _eval_pt(self) -> dict:
        return {
            kk: torch_to_numpy(vv)
            for kk, vv in self.pt_model(
                numpy_to_torch(self.coords),
                numpy_to_torch(self.atype),
                box=numpy_to_torch(self.box),
                do_atomic_virial=True,
            ).items()
        }

    def _eval_pt_expt(self) -> dict:
        coord_t = pt_expt_numpy_to_torch(self.coords)
        coord_t.requires_grad_(True)
        return {
            k: v.detach().cpu().numpy()
            for k, v in self.pt_expt_model(
                coord_t,
                pt_expt_numpy_to_torch(self.atype),
                box=pt_expt_numpy_to_torch(self.box),
                do_atomic_virial=True,
            ).items()
        }

    def test_compute_stat(self) -> None:
        self._check_statistics(self.np_sample, self.pt_sample, self.np_sample)
