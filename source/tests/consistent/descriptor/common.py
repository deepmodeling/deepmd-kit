# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import numpy as np

from deepmd.common import (
    make_default_mesh,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_JAX,
    INSTALLED_PD,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
    CommonTest,
)

if INSTALLED_PT or INSTALLED_PT_EXPT:
    import torch

    from deepmd.pt.utils.nlist import build_neighbor_list as build_neighbor_list_pt
    from deepmd.pt.utils.nlist import (
        extend_coord_with_ghosts as extend_coord_with_ghosts_pt,
    )
    from deepmd.pt_expt.runtime.env import DEVICE as PT_DEVICE
if INSTALLED_TF:
    from deepmd.tf.env import (
        GLOBAL_TF_FLOAT_PRECISION,
        tf,
    )
if INSTALLED_TF2:
    from deepmd.tf2.common import (
        to_tensorflow_array,
    )
if INSTALLED_JAX:
    from deepmd.jax.env import (
        jnp,
    )
if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict

if INSTALLED_PD:
    import paddle

    from deepmd.pd.utils.env import DEVICE as PD_DEVICE
    from deepmd.pd.utils.nlist import build_neighbor_list as build_neighbor_list_pd
    from deepmd.pd.utils.nlist import (
        extend_coord_with_ghosts as extend_coord_with_ghosts_pd,
    )


class DescriptorTest(CommonTest):
    """Compare descriptors on the same water geometry and neighbor layout."""

    mixed_types = False
    charge_spin: np.ndarray | None = None

    def setUp(self) -> None:
        super().setUp()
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
        )
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        )
        self.natoms = np.array([6, 6, 2, 4], dtype=np.int32)

        precision = self.data.get("precision", "float64")
        if precision == "float32":
            self.rtol = self.atol = 1e-4
        elif precision != "float64":
            raise ValueError(f"Unknown precision: {precision}")

    def extract_ret(self, ret: Any, backend: Any) -> tuple[np.ndarray, ...]:
        return (ret[0],)

    def build_tf(
        self, obj: Any, suffix: str
    ) -> tuple[list[Any], dict[Any, np.ndarray]]:
        t_coord = tf.placeholder(GLOBAL_TF_FLOAT_PRECISION, [None], name="i_coord")
        t_type = tf.placeholder(tf.int32, [None], name="i_type")
        t_natoms = tf.placeholder(tf.int32, self.natoms.shape, name="i_natoms")
        t_box = tf.placeholder(GLOBAL_TF_FLOAT_PRECISION, [9], name="i_box")
        t_mesh = tf.placeholder(tf.int32, [None], name="i_mesh")
        t_des = obj.build(
            t_coord,
            t_type,
            t_natoms,
            t_box,
            t_mesh,
            {},
            suffix=suffix,
        )
        # ensure get_dim_out gives the correct shape
        t_des = tf.reshape(t_des, [1, self.natoms[0], obj.get_dim_out()])
        return [t_des, obj.get_rot_mat()], {
            t_coord: self.coords,
            t_type: self.atype,
            t_natoms: self.natoms,
            t_box: self.box,
            t_mesh: make_default_mesh(True, False),
        }

    def eval_dp(self, dp_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            self.coords.reshape(1, -1, 3),
            self.atype.reshape(1, -1),
            self.box.reshape(1, 3, 3),
            dp_obj.get_rcut(),
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.natoms[0],
            dp_obj.get_rcut(),
            dp_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        kwargs = {"nlist": nlist, "mapping": mapping, "fparam": None}
        if hasattr(dp_obj, "get_dim_chg_spin") and dp_obj.get_dim_chg_spin() > 0:
            kwargs["charge_spin"] = self.charge_spin
        return dp_obj(ext_coords, ext_atype, **kwargs)

    def eval_pt(self, pt_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts_pt(
            torch.from_numpy(self.coords).to(PT_DEVICE).reshape(1, -1, 3),
            torch.from_numpy(self.atype).to(PT_DEVICE).reshape(1, -1),
            torch.from_numpy(self.box).to(PT_DEVICE).reshape(1, 3, 3),
            pt_obj.get_rcut(),
        )
        nlist = build_neighbor_list_pt(
            ext_coords,
            ext_atype,
            self.natoms[0],
            pt_obj.get_rcut(),
            pt_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        charge_spin_pt = (
            torch.from_numpy(self.charge_spin).to(PT_DEVICE)
            if self.charge_spin is not None
            else None
        )
        kwargs = {"nlist": nlist, "mapping": mapping, "fparam": None}
        if hasattr(pt_obj, "get_dim_chg_spin") and pt_obj.get_dim_chg_spin() > 0:
            kwargs["charge_spin"] = charge_spin_pt
        return [
            x.detach().cpu().numpy() if torch.is_tensor(x) else x
            for x in pt_obj(ext_coords, ext_atype, **kwargs)
        ]

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            torch.from_numpy(self.coords).to(PT_DEVICE).reshape(1, -1, 3),
            torch.from_numpy(self.atype).to(PT_DEVICE).reshape(1, -1),
            torch.from_numpy(self.box).to(PT_DEVICE).reshape(1, 3, 3),
            pt_expt_obj.get_rcut(),
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.natoms[0],
            pt_expt_obj.get_rcut(),
            pt_expt_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        charge_spin_pt = (
            torch.from_numpy(self.charge_spin).to(PT_DEVICE)
            if self.charge_spin is not None
            else None
        )
        kwargs = {"nlist": nlist, "mapping": mapping, "fparam": None}
        if (
            hasattr(pt_expt_obj, "get_dim_chg_spin")
            and pt_expt_obj.get_dim_chg_spin() > 0
        ):
            kwargs["charge_spin"] = charge_spin_pt
        return [
            x.detach().cpu().numpy() if torch.is_tensor(x) else x
            for x in pt_expt_obj(ext_coords, ext_atype, **kwargs)
        ]

    def eval_tf2(self, tf2_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            self.coords.reshape(1, -1, 3),
            self.atype.reshape(1, -1),
            self.box.reshape(1, 3, 3),
            tf2_obj.get_rcut(),
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.natoms[0],
            tf2_obj.get_rcut(),
            tf2_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        kwargs = {
            "nlist": to_tensorflow_array(nlist),
            "mapping": to_tensorflow_array(mapping),
            "fparam": None,
        }
        if hasattr(tf2_obj, "get_dim_chg_spin") and tf2_obj.get_dim_chg_spin() > 0:
            kwargs["charge_spin"] = to_tensorflow_array(self.charge_spin)
        return [
            to_numpy_array(x)
            for x in tf2_obj(
                to_tensorflow_array(ext_coords),
                to_tensorflow_array(ext_atype),
                **kwargs,
            )
        ]

    def eval_jax(self, jax_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            jnp.array(self.coords).reshape(1, -1, 3),
            jnp.array(self.atype).reshape(1, -1),
            jnp.array(self.box).reshape(1, 3, 3),
            jax_obj.get_rcut(),
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.natoms[0],
            jax_obj.get_rcut(),
            jax_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        charge_spin_jax = (
            jnp.array(self.charge_spin) if self.charge_spin is not None else None
        )
        kwargs = {"nlist": nlist, "mapping": mapping, "fparam": None}
        if hasattr(jax_obj, "get_dim_chg_spin") and jax_obj.get_dim_chg_spin() > 0:
            kwargs["charge_spin"] = charge_spin_jax
        return [
            np.asarray(x) if isinstance(x, jnp.ndarray) else x
            for x in jax_obj(ext_coords, ext_atype, **kwargs)
        ]

    def eval_pd(self, pd_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts_pd(
            paddle.to_tensor(self.coords).to(PD_DEVICE).reshape([1, -1, 3]),
            paddle.to_tensor(self.atype).to(PD_DEVICE).reshape([1, -1]),
            paddle.to_tensor(self.box).to(PD_DEVICE).reshape([1, 3, 3]),
            pd_obj.get_rcut(),
        )
        nlist = build_neighbor_list_pd(
            ext_coords,
            ext_atype,
            self.natoms[0],
            pd_obj.get_rcut(),
            pd_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        charge_spin_pd = (
            paddle.to_tensor(self.charge_spin).to(PD_DEVICE)
            if self.charge_spin is not None
            else None
        )
        kwargs = {"nlist": nlist, "mapping": mapping}
        if charge_spin_pd is not None:
            kwargs["charge_spin"] = charge_spin_pd
        return [
            x.detach().cpu().numpy() if paddle.is_tensor(x) else x
            for x in pd_obj(
                ext_coords,
                ext_atype,
                **kwargs,
            )
        ]

    def eval_array_api_strict(self, array_api_strict_obj: Any) -> Any:
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            array_api_strict.asarray(self.coords.reshape(1, -1, 3)),
            array_api_strict.asarray(self.atype.reshape(1, -1)),
            array_api_strict.asarray(self.box.reshape(1, 3, 3)),
            array_api_strict_obj.get_rcut(),
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.natoms[0],
            array_api_strict_obj.get_rcut(),
            array_api_strict_obj.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        charge_spin_array_api = (
            array_api_strict.asarray(self.charge_spin)
            if self.charge_spin is not None
            else None
        )
        kwargs = {"nlist": nlist, "mapping": mapping, "fparam": None}
        if (
            hasattr(array_api_strict_obj, "get_dim_chg_spin")
            and array_api_strict_obj.get_dim_chg_spin() > 0
        ):
            kwargs["charge_spin"] = charge_spin_array_api
        return [
            to_numpy_array(x) if hasattr(x, "__array_namespace__") else x
            for x in array_api_strict_obj(ext_coords, ext_atype, **kwargs)
        ]


class DescriptorAPITest:
    """Compare the dpmodel and PyTorch descriptor interfaces."""

    def _assert_method_equal(
        self, ref_obj: Any, obj: Any, method_name: str, err_msg: str
    ) -> None:
        """Assert a method returns the same value on both objects.

        Handles the case where a method raises NotImplementedError or
        AttributeError: both objects must raise for the check to pass.
        """
        ref_raised = False
        obj_raised = False
        ref_val = obj_val = None
        try:
            ref_val = getattr(ref_obj, method_name)()
        except (NotImplementedError, AttributeError):
            ref_raised = True
        try:
            obj_val = getattr(obj, method_name)()
        except (NotImplementedError, AttributeError):
            obj_raised = True
        self.assertEqual(
            ref_raised,
            obj_raised,
            msg=f"{err_msg}: {method_name} raised/not-raised mismatch",
        )
        if not ref_raised:
            self.assertEqual(ref_val, obj_val, msg=f"{err_msg}: {method_name}")

    def _assert_descriptor_api_equal(
        self, ref_obj: Any, obj: Any, err_msg: str
    ) -> None:
        """Assert that all BaseDescriptor API methods return consistent values."""
        for method_name in [
            "get_rcut",
            "get_rcut_smth",
            "get_sel",
            "get_ntypes",
            "get_type_map",
            "get_dim_out",
            "get_dim_emb",
            "mixed_types",
            "has_message_passing",
            "need_sorted_nlist_for_lower",
            "get_env_protection",
            "get_nsel",
            "get_nnei",
        ]:
            self._assert_method_equal(ref_obj, obj, method_name, err_msg=err_msg)

    def test_descriptor_api(self) -> None:
        if self.skip_dp or (self.skip_pt and self.skip_pt_expt):
            self.skipTest("Requires dpmodel and a supported PyTorch backend")
        dp = self.init_backend_cls(self.dp_class)
        if not self.skip_pt:
            self._assert_descriptor_api_equal(
                dp, self.init_backend_cls(self.pt_class), "DP vs PT"
            )
        if not self.skip_pt_expt:
            self._assert_descriptor_api_equal(
                dp, self.init_backend_cls(self.pt_expt_class), "DP vs PT_EXPT"
            )
