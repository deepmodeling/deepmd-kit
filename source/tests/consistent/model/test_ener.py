# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as EnergyModelDP
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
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
    INSTALLED_PD,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
    SKIP_FLAG,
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
    from deepmd.pt.model.model.ener_model import EnergyModel as EnergyModelPT
    from deepmd.pt.utils.utils import to_numpy_array as torch_to_numpy
    from deepmd.pt_expt.runtime.tensor import to_torch_tensor as numpy_to_torch
else:
    EnergyModelPT = None
if INSTALLED_TF:
    from deepmd.tf.model.ener import EnerModel as EnergyModelTF
else:
    EnergyModelTF = None
if INSTALLED_TF2:
    from deepmd.tf2.model import EnergyModel as EnergyModelTF2
    from deepmd.tf2.model.model import get_model as get_model_tf2
else:
    EnergyModelTF2 = None
if INSTALLED_PD:
    from deepmd.pd.model.model import get_model as get_model_pd
    from deepmd.pd.model.model.ener_model import EnergyModel as EnergyModelPD
    from deepmd.pd.utils.utils import to_numpy_array as paddle_to_numpy
    from deepmd.pd.utils.utils import to_paddle_tensor as numpy_to_paddle
else:
    EnergyModelPD = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import to_torch_array as pt_expt_numpy_to_torch
    from deepmd.pt_expt.model import EnergyModel as EnergyModelPTExpt
else:
    EnergyModelPTExpt = None
from deepmd.utils.argcheck import (
    model_args,
)

if INSTALLED_JAX:
    from deepmd.jax.common import (
        to_jax_array,
    )
    from deepmd.jax.model import EnergyModel as EnergyModelJAX
    from deepmd.jax.model.model import get_model as get_model_jax
else:
    EnergyModelJAX = None


MODEL_EXCLUSION_CURATED_CASES = (
    ([], []),
    ([], [1]),
    ([[0, 1]], []),
    ([[0, 1]], [1]),
)

ENER_CHG_SPIN_EBD_FPARAM_CURATED_CASES = (
    ("no_chg_spin",),
    ("explicit_chg_spin",),
    ("default_chg_spin",),
)


@parameterized_cases(*MODEL_EXCLUSION_CURATED_CASES)
class TestEner(CommonTest, ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type_map": ["O", "H"],
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 0.50,
                "rcut": 6.00,
                "neuron": [
                    3,
                    6,
                ],
                "resnet_dt": False,
                "axis_neuron": 2,
                "precision": "float64",
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [
                    5,
                    5,
                ],
                "resnet_dt": True,
                "precision": "float64",
                "seed": 1,
            },
        }

    tf_class = EnergyModelTF
    tf2_class = EnergyModelTF2
    dp_class = EnergyModelDP
    pt_class = EnergyModelPT
    pd_class = EnergyModelPD
    pt_expt_class = EnergyModelPTExpt
    jax_class = EnergyModelJAX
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
        if not self.skip_pd:
            return self.RefBackend.PD
        if not self.skip_dp:
            return self.RefBackend.DP
        raise ValueError("No available reference")

    @property
    def skip_tf(self):
        return not INSTALLED_TF or (
            self.data["pair_exclude_types"] != []
            or self.data["atom_exclude_types"] != []
        )

    @property
    def skip_tf2(self) -> bool:
        # tf2 folds model-level pair_exclude_types into the nlist at BUILD time
        # (decision #18/A4): the eager upper path (dp_model.call_common) passes
        # pair_excl through, so exclusion IS exercised here — do not skip it (it
        # is the regression guard for that path).
        return not INSTALLED_TF2

    @property
    def skip_jax(self) -> bool:
        return not INSTALLED_JAX

    def pass_data_to_cls(self, cls, data) -> Any:
        """Pass data to the class."""
        data = data.copy()
        if cls is EnergyModelDP:
            return get_model_dp(data)
        elif cls is EnergyModelPT:
            model = get_model_pt(data)
            model.atomic_model.out_bias.uniform_()
            return model
        elif cls is EnergyModelPTExpt:
            dp_model = get_model_dp(data)
            return EnergyModelPTExpt.deserialize(dp_model.serialize())
        elif cls is EnergyModelTF2:
            return get_model_tf2(data)
        elif cls is EnergyModelJAX:
            return get_model_jax(data)
        elif cls is EnergyModelPD:
            return get_model_pd(data)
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

    def eval_pd(self, pd_obj: Any) -> Any:
        return self.eval_pd_model(
            pd_obj,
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
                ret[2].ravel(),
                ret[3].ravel(),
                ret[4].ravel(),
            )
        elif backend is self.RefBackend.DP:
            return (
                ret["energy"].ravel(),
                ret["atom_energy"].ravel(),
                SKIP_FLAG,
                SKIP_FLAG,
                SKIP_FLAG,
            )
        elif backend in {
            self.RefBackend.PT,
            self.RefBackend.PT_EXPT,
            self.RefBackend.JAX,
            self.RefBackend.TF2,
            self.RefBackend.PD,
        }:
            return (
                ret["energy"].ravel(),
                ret["atom_energy"].ravel(),
                ret["force"].ravel(),
                ret["virial"].ravel(),
                ret["atom_virial"].ravel(),
            )
        raise ValueError(f"Unknown backend: {backend}")


@parameterized_cases(*MODEL_EXCLUSION_CURATED_CASES)
class TestEnerLower(CommonTest, ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type_map": ["O", "H"],
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 0.50,
                "rcut": 6.00,
                "neuron": [
                    3,
                    6,
                ],
                "resnet_dt": False,
                "axis_neuron": 2,
                "precision": "float64",
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [
                    5,
                    5,
                ],
                "resnet_dt": True,
                "precision": "float64",
                "seed": 1,
            },
        }

    tf_class = EnergyModelTF
    tf2_class = EnergyModelTF2
    dp_class = EnergyModelDP
    pt_class = EnergyModelPT
    pt_expt_class = EnergyModelPTExpt
    jax_class = EnergyModelJAX
    pd_class = EnergyModelPD
    args = model_args()

    def get_reference_backend(self):
        """Get the reference backend.

        We need a reference backend that can reproduce forces.
        """
        if not self.skip_pt:
            return self.RefBackend.PT
        if not self.skip_pt_expt and self.pt_expt_class is not None:
            return self.RefBackend.PT_EXPT
        if not self.skip_jax:
            return self.RefBackend.JAX
        if not self.skip_dp:
            return self.RefBackend.DP
        if not self.skip_pd:
            return self.RefBackend.PD
        raise ValueError("No available reference")

    @property
    def skip_tf(self) -> bool:
        # TF does not have lower interface
        return True

    @property
    def skip_tf2(self) -> bool:
        # See TestEner.skip_tf2: tf2 supports model-level pair_exclude_types via
        # the build seam, so exclusion is exercised (regression guard).
        return not INSTALLED_TF2

    @property
    def skip_jax(self) -> bool:
        return not INSTALLED_JAX

    def pass_data_to_cls(self, cls, data) -> Any:
        """Pass data to the class."""
        data = data.copy()
        if cls is EnergyModelDP:
            return get_model_dp(data)
        elif cls is EnergyModelPT:
            return get_model_pt(data)
        elif cls is EnergyModelPTExpt:
            dp_model = get_model_dp(data)
            return EnergyModelPTExpt.deserialize(dp_model.serialize())
        elif cls is EnergyModelTF2:
            return get_model_tf2(data)
        elif cls is EnergyModelJAX:
            return get_model_jax(data)
        elif cls is EnergyModelPD:
            return get_model_pd(data)
        return cls(**data, **self.additional_data)

    def setUp(self) -> None:
        CommonTest.setUp(self)

        self.ntypes = 2
        coords = np.array(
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
        atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32).reshape(1, -1)
        box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, 9)

        rcut = 6.0
        nframes, nloc = atype.shape[:2]
        coord_normalized = normalize_coord(
            coords.reshape(nframes, nloc, 3),
            box.reshape(nframes, 3, 3),
        )
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized, atype, box, rcut
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            nloc,
            6.0,
            [20, 20],
            distinguish_types=True,
            # model-level pair exclusion is a nlist-BUILD transform (decision
            # #18/A4): the dpmodel-family lowers consume a pre-excluded nlist;
            # legacy pt/pd re-apply internally, which is an idempotent no-op.
            pair_excl=PairExcludeMask(
                self.ntypes, [tuple(p) for p in self.data["pair_exclude_types"]]
            )
            if self.data["pair_exclude_types"]
            else None,
        )
        extended_coord = extended_coord.reshape(nframes, -1, 3)
        self.nlist = nlist
        self.extended_coord = extended_coord
        self.extended_atype = extended_atype
        self.mapping = mapping

    def build_tf(self, obj: Any, suffix: str) -> tuple[list, dict]:
        raise NotImplementedError("no TF in this test")

    def eval_dp(self, dp_obj: Any) -> Any:
        return dp_obj.call_lower(
            self.extended_coord,
            self.extended_atype,
            self.nlist,
            self.mapping,
            do_atomic_virial=True,
        )

    def eval_pt(self, pt_obj: Any) -> Any:
        return {
            kk: torch_to_numpy(vv)
            for kk, vv in pt_obj.forward_lower(
                numpy_to_torch(self.extended_coord),
                numpy_to_torch(self.extended_atype),
                numpy_to_torch(self.nlist),
                numpy_to_torch(self.mapping),
                do_atomic_virial=True,
            ).items()
        }

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        coord_tensor = pt_expt_numpy_to_torch(self.extended_coord)
        coord_tensor.requires_grad_(True)
        return {
            kk: vv.detach().cpu().numpy() if vv is not None else None
            for kk, vv in pt_expt_obj.call_lower(
                coord_tensor,
                pt_expt_numpy_to_torch(self.extended_atype),
                pt_expt_numpy_to_torch(self.nlist),
                pt_expt_numpy_to_torch(self.mapping),
                do_atomic_virial=True,
            ).items()
        }

    def eval_tf2(self, tf2_obj: Any) -> Any:
        return {
            kk: to_numpy_array(vv)
            for kk, vv in tf2_obj.call_lower(
                self.extended_coord,
                self.extended_atype,
                self.nlist,
                self.mapping,
                do_atomic_virial=True,
            ).items()
        }

    def eval_jax(self, jax_obj: Any) -> Any:
        return {
            kk: to_numpy_array(vv)
            for kk, vv in jax_obj.call_lower(
                to_jax_array(self.extended_coord),
                to_jax_array(self.extended_atype),
                to_jax_array(self.nlist),
                to_jax_array(self.mapping),
                do_atomic_virial=True,
            ).items()
        }

    def eval_pd(self, pd_obj: Any) -> Any:
        return {
            kk: paddle_to_numpy(vv)
            for kk, vv in pd_obj.forward_lower(
                numpy_to_paddle(self.extended_coord),
                numpy_to_paddle(self.extended_atype),
                numpy_to_paddle(self.nlist),
                numpy_to_paddle(self.mapping),
                do_atomic_virial=True,
            ).items()
        }

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        # shape not matched. ravel...
        if backend is self.RefBackend.DP:
            return (
                ret["energy"].ravel(),
                ret["atom_energy"].ravel(),
                SKIP_FLAG,
                SKIP_FLAG,
                SKIP_FLAG,
            )
        elif backend is self.RefBackend.PT_EXPT:
            return (
                ret["energy_redu"].ravel(),
                ret["energy"].ravel(),
                ret["energy_derv_r"].ravel(),
                ret["energy_derv_c_redu"].ravel(),
                ret["energy_derv_c"].ravel(),
            )
        elif backend in {
            self.RefBackend.PT,
            self.RefBackend.JAX,
            self.RefBackend.TF2,
            self.RefBackend.PD,
        }:
            return (
                ret["energy"].ravel(),
                ret["atom_energy"].ravel(),
                ret["extended_force"].ravel(),
                ret["virial"].ravel(),
                ret["extended_virial"].ravel(),
            )
        raise ValueError(f"Unknown backend: {backend}")


class _EnerHead:
    pt_class = EnergyModelPT
    pt_expt_class = EnergyModelPTExpt
    output_name = "energy"
    output_size = 1
    output_keys = ("energy", "atom_energy")
    fitting: ClassVar[dict] = {}


@unittest.skipUnless(INSTALLED_PT and INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestEnerModelAPIs(_EnerHead, StandardModelAPITest, unittest.TestCase):
    has_grad = True
    descriptor: ClassVar[dict] = {
        "rcut_smth": 0.5,
        "neuron": [3, 6],
        "axis_neuron": 2,
    }
    fitting: ClassVar[dict] = {"neuron": [5, 5]}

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
        pt_model = EnergyModelPT.deserialize(serialized)
        pe_model = EnergyModelPTExpt.deserialize(serialized)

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

    def test_change_type_map_new_type(self) -> None:
        """Types without donor statistics receive zero bias and unit scale."""
        large_tm = ["H", "X1", "X2", "O", "B"]
        dp_model = self._type_map_model(["O", "H"], seed=1)

        # Set non-zero out_bias so the remap is non-trivial
        dp_bias_orig = to_numpy_array(dp_model.get_out_bias()).copy()
        new_bias = dp_bias_orig.copy()
        new_bias[:, 0, :] = 1.5  # type 0 ("O")
        new_bias[:, 1, :] = -3.7  # type 1 ("H")
        dp_model.set_out_bias(new_bias)

        # Snapshot out_std before change_type_map for remap verification
        dp_std_before = to_numpy_array(dp_model.atomic_model.out_std).copy()

        # Build pt and pt_expt models from dp serialization
        pt_model = EnergyModelPT.deserialize(dp_model.serialize())
        pt_expt_model = EnergyModelPTExpt.deserialize(dp_model.serialize())

        # Extend type map with new types (no model_with_new_type_stat)
        dp_model.change_type_map(large_tm)
        pt_model.change_type_map(large_tm)
        pt_expt_model.change_type_map(large_tm)

        # All should have the new type_map
        self.assertEqual(dp_model.get_type_map(), large_tm)
        self.assertEqual(pt_model.get_type_map(), large_tm)
        self.assertEqual(pt_expt_model.get_type_map(), large_tm)

        # Out_bias should be consistent across all backends
        dp_bias_new = to_numpy_array(dp_model.get_out_bias())
        pt_bias_new = torch_to_numpy(pt_model.get_out_bias())
        pt_expt_bias_new = to_numpy_array(pt_expt_model.get_out_bias())

        np.testing.assert_allclose(
            dp_bias_new,
            pt_bias_new,
            rtol=1e-10,
            atol=1e-10,
            err_msg="dp vs pt out_bias mismatch after change_type_map with new types",
        )
        np.testing.assert_allclose(
            dp_bias_new,
            pt_expt_bias_new,
            rtol=1e-10,
            atol=1e-10,
            err_msg="dp vs pt_expt out_bias mismatch after change_type_map with new types",
        )

        # Verify remap correctness:
        # large_tm = ["H", "X1", "X2", "O", "B"]
        # old "O" (index 0) -> new index 3
        # old "H" (index 1) -> new index 0
        # new types X1(1), X2(2), B(4) -> bias should be 0
        np.testing.assert_allclose(
            dp_bias_new[:, 3, :],
            new_bias[:, 0, :],  # O
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            dp_bias_new[:, 0, :],
            new_bias[:, 1, :],  # H
            rtol=1e-10,
            atol=1e-10,
        )
        for idx in [1, 2, 4]:  # X1, X2, B
            np.testing.assert_allclose(
                dp_bias_new[:, idx, :],
                0.0,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"new type at index {idx} should have zero bias",
            )

        # Out_std for new types should be 1.0 (default)
        dp_std_new = to_numpy_array(dp_model.atomic_model.out_std)
        pt_std_new = torch_to_numpy(pt_model.atomic_model.out_std)
        pt_expt_std_new = to_numpy_array(pt_expt_model.atomic_model.out_std)

        np.testing.assert_allclose(
            dp_std_new,
            pt_std_new,
            rtol=1e-10,
            atol=1e-10,
            err_msg="dp vs pt out_std mismatch after change_type_map with new types",
        )
        np.testing.assert_allclose(
            dp_std_new,
            pt_expt_std_new,
            rtol=1e-10,
            atol=1e-10,
            err_msg="dp vs pt_expt out_std mismatch after change_type_map with new types",
        )
        # Verify old types' std was remapped correctly
        # old "O" (index 0) -> new index 3, old "H" (index 1) -> new index 0
        np.testing.assert_allclose(
            dp_std_new[:, 3, :],
            dp_std_before[:, 0, :],  # O
            rtol=1e-10,
            atol=1e-10,
            err_msg="out_std for O should be remapped from old index 0",
        )
        np.testing.assert_allclose(
            dp_std_new[:, 0, :],
            dp_std_before[:, 1, :],  # H
            rtol=1e-10,
            atol=1e-10,
            err_msg="out_std for H should be remapped from old index 1",
        )
        for idx in [1, 2, 4]:  # X1, X2, B
            np.testing.assert_allclose(
                dp_std_new[:, idx, :],
                1.0,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"new type at index {idx} should have unit std",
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
                "neuron": [5, 5],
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
class TestEnerComputeOrLoadStat(_EnerHead, StandardModelStatTest, unittest.TestCase):
    """Check DPA3 statistics with the ener fitting network."""


@parameterized_cases(*ENER_CHG_SPIN_EBD_FPARAM_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT and INSTALLED_PT_EXPT, "PT and PT_EXPT are required")
class TestEnerChgSpinEbdFparam(unittest.TestCase):
    """Test dp/pt/pt_expt/pd model forward consistency for add_chg_spin_ebd with three modes.

    - no_chg_spin: add_chg_spin_ebd=False (baseline)
    - explicit_chg_spin: add_chg_spin_ebd=True, charge_spin provided
    - default_chg_spin: add_chg_spin_ebd=True, default_chg_spin=[5,1], charge_spin=None
    """

    def setUp(self) -> None:
        (self.cs_mode,) = self.param

        add_chg_spin_ebd = self.cs_mode != "no_chg_spin"
        fitting_cfg: dict[str, Any] = {
            "neuron": [10, 10],
            "precision": "float64",
            "seed": 1,
        }
        descriptor_cfg: dict[str, Any] = {
            "type": "dpa3",
            "repflow": {
                "n_dim": 20,
                "e_dim": 10,
                "a_dim": 8,
                "nlayers": 3,
                "e_rcut": 6.0,
                "e_rcut_smth": 5.0,
                "e_sel": 10,
                "a_rcut": 4.0,
                "a_rcut_smth": 3.5,
                "a_sel": 8,
                "axis_neuron": 4,
                "update_angle": True,
                "update_style": "res_residual",
                "update_residual": 0.1,
                "update_residual_init": "const",
            },
            "precision": "float64",
            "seed": 1,
            "add_chg_spin_ebd": add_chg_spin_ebd,
        }
        if self.cs_mode == "default_chg_spin":
            descriptor_cfg["default_chg_spin"] = [5.0, 1.0]

        data = model_args().normalize_value(
            {
                "type_map": ["O", "H"],
                "descriptor": descriptor_cfg,
                "fitting_net": fitting_cfg,
            },
            trim_pattern="_*",
        )

        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.pt_model = EnergyModelPT.deserialize(serialized)
        self.pt_expt_model = EnergyModelPTExpt.deserialize(serialized)
        if INSTALLED_PD:
            self.pd_model = EnergyModelPD.deserialize(serialized)

        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                0.25,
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

        # charge_spin: charge=5, spin=1; only set in explicit mode.
        if self.cs_mode == "explicit_chg_spin":
            self.charge_spin_np = np.array([[5, 1]], dtype=GLOBAL_NP_FLOAT_PRECISION)
        else:
            self.charge_spin_np = None

    def test_forward_consistency(self) -> None:
        dp_ret = self.dp_model(
            self.coords, self.atype, box=self.box, charge_spin=self.charge_spin_np
        )
        pt_ret = {
            kk: torch_to_numpy(vv)
            for kk, vv in self.pt_model(
                numpy_to_torch(self.coords),
                numpy_to_torch(self.atype),
                box=numpy_to_torch(self.box),
                charge_spin=numpy_to_torch(self.charge_spin_np),
                do_atomic_virial=True,
            ).items()
        }
        coord_t = pt_expt_numpy_to_torch(self.coords)
        coord_t.requires_grad_(True)
        pe_ret = {
            k: v.detach().cpu().numpy()
            for k, v in self.pt_expt_model(
                coord_t,
                pt_expt_numpy_to_torch(self.atype),
                box=pt_expt_numpy_to_torch(self.box),
                charge_spin=pt_expt_numpy_to_torch(self.charge_spin_np),
                do_atomic_virial=True,
            ).items()
        }
        for key in ("energy", "atom_energy"):
            np.testing.assert_allclose(
                dp_ret[key],
                pt_ret[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"dp vs pt mismatch in {key} (mode={self.cs_mode})",
            )
            np.testing.assert_allclose(
                dp_ret[key],
                pe_ret[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"dp vs pt_expt mismatch in {key} (mode={self.cs_mode})",
            )
        if INSTALLED_PD:
            pd_ret = {
                kk: paddle_to_numpy(vv)
                for kk, vv in self.pd_model(
                    numpy_to_paddle(self.coords),
                    numpy_to_paddle(self.atype),
                    box=numpy_to_paddle(self.box),
                    charge_spin=numpy_to_paddle(self.charge_spin_np),
                    do_atomic_virial=True,
                ).items()
            }
            for key in ("energy", "atom_energy"):
                np.testing.assert_allclose(
                    dp_ret[key],
                    pd_ret[key],
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"dp vs pd mismatch in {key} (mode={self.cs_mode})",
                )
