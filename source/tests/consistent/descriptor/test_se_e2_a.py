# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DescrptSeADP

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_JAX,
    INSTALLED_PD,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
    parameterized_cases,
)
from .common import (
    DescriptorAPITest,
    DescriptorTest,
)

if INSTALLED_PT:
    import torch

    from deepmd.pt.model.descriptor.se_a import DescrptSeA as DescrptSeAPT
    from deepmd.pt_expt.runtime import (
        env,
    )
else:
    DescrptSeAPT = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.se_e2_a import DescrptSeA as DescrptSeAPTExpt
else:
    DescrptSeAPTExpt = None
if INSTALLED_TF:
    from deepmd.tf.descriptor.se_a import DescrptSeA as DescrptSeATF
else:
    DescrptSeATF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.se_e2_a import DescrptSeA as DescrptSeATF2
else:
    DescrptSeATF2 = None
if INSTALLED_PD:
    import paddle

    from deepmd.pd.model.descriptor.se_a import DescrptSeA as DescrptSeAPD
    from deepmd.pd.utils.env import DEVICE as PD_DEVICE
else:
    DescrptSeAPD = None
from deepmd.utils.argcheck import (
    descrpt_se_a_args,
)

if INSTALLED_JAX:
    from deepmd.jax.descriptor.se_e2_a import DescrptSeA as DescrptSeAJAX
    from deepmd.jax.env import (
        jnp,
    )
else:
    DescrptSeAJAX = None
if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict

    from ...array_api_strict.descriptor.se_e2_a import (
        DescrptSeA as DescrptSeAArrayAPIStrict,
    )
else:
    DescrptSeAArrayAPIStrict = None


SE_A_CASE_FIELDS = (
    "resnet_dt",
    "type_one_side",
    "excluded_types",
    "precision",
    "env_protection",
)


SE_A_BASELINE_CASE = {
    "resnet_dt": True,
    "type_one_side": True,
    "excluded_types": [],
    "precision": "float64",
    "env_protection": 0.0,
}


def se_a_case(**overrides: Any) -> tuple:
    case = SE_A_BASELINE_CASE | overrides
    return tuple(case[field] for field in SE_A_CASE_FIELDS)


SE_A_CURATED_CASES = (
    # Baseline coverage.
    se_a_case(),
    # Core descriptor toggles.
    se_a_case(resnet_dt=False),
    se_a_case(type_one_side=False),
    se_a_case(excluded_types=[[0, 1]]),
    # Environment-protection edge cases.
    se_a_case(env_protection=1e-8),
    se_a_case(env_protection=1e-2),
    # Lower-precision smoke coverage.
    se_a_case(precision="float32"),
)


@parameterized_cases(*SE_A_CURATED_CASES)
class TestSeA(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    skip_pd = not INSTALLED_PD
    skip_pt_expt = not INSTALLED_PT_EXPT
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT

    tf_class = DescrptSeATF
    tf2_class = DescrptSeATF2
    dp_class = DescrptSeADP
    pt_class = DescrptSeAPT
    pt_expt_class = DescrptSeAPTExpt
    jax_class = DescrptSeAJAX
    pd_class = DescrptSeAPD
    array_api_strict_class = DescrptSeAArrayAPIStrict
    args = descrpt_se_a_args()

    @property
    def skip_tf(self) -> bool:
        return not INSTALLED_TF or self.data["env_protection"] != 0.0

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            type_one_side,
            excluded_types,
            precision,
            env_protection,
        ) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "axis_neuron": 3,
            "resnet_dt": resnet_dt,
            "type_one_side": type_one_side,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "seed": 1145141919810,
            "activation_function": "relu",
        }

    def setUp(self) -> None:
        super().setUp()
        # TensorFlow requires sorted types for two-sided embeddings.
        if not self.data["type_one_side"]:
            idx = np.argsort(self.atype)
            self.atype = self.atype[idx]
            self.coords = self.coords.reshape(-1, 3)[idx].ravel()

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])


SE_A_STAT_CASES = (
    # Statistics path exercises the float64 baseline, a type_one_side=False
    # variant, and env-protection variants.
    se_a_case(),
    se_a_case(type_one_side=False),
    se_a_case(env_protection=1e-8),
    se_a_case(env_protection=1e-2),
)


@parameterized_cases(*SE_A_STAT_CASES)
class TestSeAStat(DescriptorTest, unittest.TestCase):
    skip_pd = not INSTALLED_PD
    skip_pt_expt = not INSTALLED_PT_EXPT
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_tf = True

    tf_class = DescrptSeATF
    tf2_class = DescrptSeATF2
    dp_class = DescrptSeADP
    pt_class = DescrptSeAPT
    pt_expt_class = DescrptSeAPTExpt
    jax_class = DescrptSeAJAX
    pd_class = DescrptSeAPD
    array_api_strict_class = DescrptSeAArrayAPIStrict
    args = descrpt_se_a_args()

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            type_one_side,
            excluded_types,
            precision,
            env_protection,
        ) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "axis_neuron": 3,
            "resnet_dt": resnet_dt,
            "type_one_side": type_one_side,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "seed": 1145141919810,
        }

    def setUp(self) -> None:
        super().setUp()
        # TensorFlow requires sorted types for two-sided embeddings.
        if not self.data["type_one_side"]:
            idx = np.argsort(self.atype)
            self.atype = self.atype[idx]
            self.coords = self.coords.reshape(-1, 3)[idx].ravel()

    def eval_dp(self, dp_obj: Any) -> Any:
        dp_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": self.coords.reshape(-1, self.natoms[0], 3),
                    "atype": self.atype.reshape(1, -1),
                    "box": self.box.reshape(1, 3, 3),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_dp(dp_obj)

    def eval_pt(self, pt_obj: Any) -> Any:
        pt_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": torch.from_numpy(self.coords)
                    .reshape(-1, self.natoms[0], 3)
                    .to(env.DEVICE),
                    "atype": torch.from_numpy(self.atype.reshape(1, -1)).to(env.DEVICE),
                    "box": torch.from_numpy(self.box.reshape(1, 3, 3)).to(env.DEVICE),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_pt(pt_obj)

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        pt_expt_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": torch.from_numpy(self.coords)
                    .reshape(-1, self.natoms[0], 3)
                    .to(env.DEVICE),
                    "atype": torch.from_numpy(self.atype.reshape(1, -1)).to(env.DEVICE),
                    "box": torch.from_numpy(self.box.reshape(1, 3, 3)).to(env.DEVICE),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_pt_expt(pt_expt_obj)

    def eval_tf2(self, tf2_obj: Any) -> Any:
        tf2_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": self.coords.reshape(-1, self.natoms[0], 3),
                    "atype": self.atype.reshape(1, -1),
                    "box": self.box.reshape(1, 3, 3),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_tf2(tf2_obj)

    def eval_jax(self, jax_obj: Any) -> Any:
        jax_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": jnp.array(self.coords).reshape(-1, self.natoms[0], 3),
                    "atype": jnp.array(self.atype.reshape(1, -1)),
                    "box": jnp.array(self.box.reshape(1, 3, 3)),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_jax(jax_obj)

    def eval_pd(self, pd_obj: Any) -> Any:
        pd_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": paddle.to_tensor(
                        self.coords.reshape(-1, self.natoms[0], 3)
                    ).to(PD_DEVICE),
                    "atype": paddle.to_tensor(self.atype.reshape(1, -1)).to(PD_DEVICE),
                    "box": paddle.to_tensor(self.box.reshape(1, 3, 3)).to(PD_DEVICE),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_pd(pd_obj)

    def eval_array_api_strict(self, array_api_strict_obj: Any) -> Any:
        array_api_strict_obj.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": array_api_strict.asarray(
                        self.coords.reshape(-1, self.natoms[0], 3)
                    ),
                    "atype": array_api_strict.asarray(self.atype.reshape(1, -1)),
                    "box": array_api_strict.asarray(self.box.reshape(1, 3, 3)),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().eval_array_api_strict(array_api_strict_obj)

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])
