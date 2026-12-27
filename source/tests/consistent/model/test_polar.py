# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.model.polar_model import PolarModel as PolarModelDP
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ..common import (
    INSTALLED_JAX,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
    CommonTest,
    parameterized_cases,
)
from .common import (
    MODEL_STAT_CURATED_CASES,
    ModelTest,
    StandardModelAPITest,
    StandardModelStatTest,
)

if INSTALLED_PT:
    from deepmd.pt.model.model import get_model as get_model_pt
    from deepmd.pt.model.model.polar_model import PolarModel as PolarModelPT
    from deepmd.pt.utils.utils import to_numpy_array as torch_to_numpy
    from deepmd.pt_expt.runtime.tensor import to_torch_tensor as numpy_to_torch
else:
    PolarModelPT = None
if INSTALLED_TF:
    from deepmd.tf.model.tensor import PolarModel as PolarModelTF
else:
    PolarModelTF = None
if INSTALLED_TF2:
    from deepmd.tf2.model import PolarModel as PolarModelTF2
    from deepmd.tf2.model.model import get_model as get_model_tf2
else:
    PolarModelTF2 = None
if INSTALLED_JAX:
    from deepmd.jax.model import PolarModel as PolarModelJAX
    from deepmd.jax.model.model import get_model as get_model_jax
else:
    PolarModelJAX = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import to_torch_array as pt_expt_numpy_to_torch
    from deepmd.pt_expt.model import PolarModel as PolarModelPTExpt
else:
    PolarModelPTExpt = None
from deepmd.utils.argcheck import (
    model_args,
)


class TestPolar(CommonTest, ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        return {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 1.8,
                "rcut": 6.0,
                "neuron": [2, 4, 8],
                "resnet_dt": False,
                "axis_neuron": 8,
                "precision": "float64",
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "type": "polar",
                "neuron": [4, 4, 4],
                "resnet_dt": True,
                "numb_fparam": 0,
                "precision": "float64",
                "seed": 1,
            },
        }

    tf_class = PolarModelTF
    tf2_class = PolarModelTF2
    dp_class = PolarModelDP
    pt_class = PolarModelPT
    pt_expt_class = PolarModelPTExpt
    jax_class = PolarModelJAX
    args = model_args()
    atol = 1e-8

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
        if not self.skip_dp:
            return self.RefBackend.DP
        raise ValueError("No available reference")

    @property
    def skip_tf(self):
        return not INSTALLED_TF

    skip_tf2 = not INSTALLED_TF2

    @property
    def skip_jax(self) -> bool:
        return not INSTALLED_JAX

    def pass_data_to_cls(self, cls, data) -> Any:
        """Pass data to the class."""
        data = data.copy()
        if cls is PolarModelDP:
            return get_model_dp(data)
        elif cls is PolarModelPT:
            model = get_model_pt(data)
            model.atomic_model.out_bias.uniform_()
            return model
        elif cls is PolarModelPTExpt:
            dp_model = get_model_dp(data)
            return PolarModelPTExpt.deserialize(dp_model.serialize())
        elif cls is PolarModelTF2:
            return get_model_tf2(data)
        elif cls is PolarModelJAX:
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
            obj, self.natoms, self.coords, self.atype, self.box, suffix, ret_key="polar"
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

    def eval_tf2(self, tf2_obj: Any) -> Any:
        return self.eval_tf2_model(
            tf2_obj,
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
            return (
                ret[0].ravel(),
                ret[1].ravel(),
            )
        elif backend in {
            self.RefBackend.DP,
            self.RefBackend.PT,
            self.RefBackend.PT_EXPT,
            self.RefBackend.TF2,
            self.RefBackend.JAX,
        }:
            return (
                ret["global_polar"].ravel(),
                ret["polar"].ravel(),
            )
        raise ValueError(f"Unknown backend: {backend}")

    def test_atom_exclude_types(self):
        if self.skip_pt:
            self.skipTest("Unsupported backend")
        if self.skip_tf:
            self.skipTest("Unsupported backend")
        _ret, data = self.get_reference_ret_serialization(self.RefBackend.PT)
        data["atom_exclude_types"] = [1]
        self.reset_unique_id()
        tf_obj = self.tf_class.deserialize(data, suffix=self.unique_id)
        pt_obj = self.pt_class.deserialize(data)
        self.assertEqual(tf_obj.get_sel_type(), pt_obj.get_sel_type())


class _PolarHead:
    pt_class = PolarModelPT
    pt_expt_class = PolarModelPTExpt
    output_name = "polarizability"
    output_size = 9
    output_keys = ("global_polar", "polar")
    fitting: ClassVar[dict] = {"type": "polar"}


@unittest.skipUnless(INSTALLED_PT and INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestPolarModelAPIs(_PolarHead, StandardModelAPITest, unittest.TestCase):
    has_grad = False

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
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [20, 20],
                    "rcut_smth": 0.50,
                    "rcut": 6.00,
                    "neuron": [3, 6],
                    "resnet_dt": False,
                    "axis_neuron": 2,
                    "precision": "float64",
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "type": "polar",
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
        pt_model = PolarModelPT.deserialize(serialized)
        pe_model = PolarModelPTExpt.deserialize(serialized)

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
        for key in ("polar", "global_polar"):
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
            np.allclose(dp0["global_polar"], dp1["global_polar"]),
            "set_case_embd(0) and set_case_embd(1) produced the same global_polar",
        )

    def test_update_sel(self) -> None:
        """update_sel should return the same result on dp and pt."""
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.model.dp_model import DPModelCommon as DPModelCommonDP
        from deepmd.pt.model.model.dp_model import DPModelCommon as DPModelCommonPT

        mock_min_nbor_dist = 0.5
        mock_sel = [10, 20]
        local_jdata = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": "auto",
                "rcut_smth": 0.50,
                "rcut": 6.00,
            },
            "fitting_net": {
                "type": "polar",
                "neuron": [4, 4, 4],
            },
        }
        type_map = ["O", "H"]

        with patch(
            "deepmd.dpmodel.neighbor.update_sel.UpdateSel.get_nbor_stat",
            return_value=(mock_min_nbor_dist, mock_sel),
        ):
            dp_result, dp_min_dist = DPModelCommonDP.update_sel(
                None, type_map, local_jdata
            )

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
        self.assertIsInstance(dp_result["descriptor"]["sel"], list)
        self.assertNotEqual(dp_result["descriptor"]["sel"], "auto")


@parameterized_cases(*MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT and INSTALLED_PT_EXPT, "PT and PT_EXPT are required")
class TestPolarComputeOrLoadStat(_PolarHead, StandardModelStatTest, unittest.TestCase):
    """Check DPA3 statistics with the polar fitting network."""
