# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np
from dargs import (
    Argument,
)

from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP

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
    from deepmd.pt.model.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1PT
else:
    DescrptDPA1PT = None
if INSTALLED_TF:
    from deepmd.tf.descriptor.se_atten import DescrptDPA1Compat as DescrptDPA1TF
else:
    DescrptDPA1TF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1TF2
else:
    DescrptDPA1TF2 = None
if INSTALLED_JAX:
    from deepmd.jax.descriptor.dpa1 import DescrptDPA1 as DescriptorDPA1JAX
else:
    DescriptorDPA1JAX = None
if INSTALLED_PD:
    from deepmd.pd.model.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1PD
else:
    DescrptDPA1PD = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1PTExpt
else:
    DescrptDPA1PTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.dpa1 import DescrptDPA1 as DescriptorDPA1Strict
else:
    DescriptorDPA1Strict = None
from deepmd.utils.argcheck import (
    descrpt_se_atten_args,
)

DPA1_CASE_FIELDS = (
    "tebd_dim",
    "tebd_input_mode",
    "resnet_dt",
    "type_one_side",
    "attn",
    "attn_layer",
    "attn_dotr",
    "excluded_types",
    "env_protection",
    "set_davg_zero",
    "scaling_factor",
    "normalize",
    "temperature",
    "ln_eps",
    "smooth_type_embedding",
    "concat_output_tebd",
    "precision",
    "use_econf_tebd",
    "use_tebd_bias",
)


DPA1_BASELINE_CASE = {
    "tebd_dim": 4,
    "tebd_input_mode": "concat",
    "resnet_dt": True,
    "type_one_side": True,
    "attn": 20,
    "attn_layer": 2,
    "attn_dotr": True,
    "excluded_types": [],
    "env_protection": 0.0,
    "set_davg_zero": True,
    "scaling_factor": 1.0,
    "normalize": True,
    "temperature": 1.0,
    "ln_eps": 1e-5,
    "smooth_type_embedding": True,
    "concat_output_tebd": True,
    "precision": "float64",
    "use_econf_tebd": False,
    "use_tebd_bias": False,
}


def dpa1_case(**overrides: Any) -> tuple:
    case = DPA1_BASELINE_CASE | overrides
    return tuple(case[field] for field in DPA1_CASE_FIELDS)


DPA1_CURATED_CASES = (
    # Baseline coverage.
    dpa1_case(),
    # Alternate tebd input plumbing.
    dpa1_case(tebd_input_mode="strip"),
    # High-risk descriptor toggles.
    dpa1_case(excluded_types=[[0, 1]]),
    dpa1_case(set_davg_zero=False),
    dpa1_case(normalize=False),
    # Attention edge cases: disabled temperature path vs zero-layer path.
    dpa1_case(temperature=None),
    dpa1_case(attn_layer=0, temperature=None),
    # econf-specific path with both tebd input modes.
    dpa1_case(use_econf_tebd=True),
    dpa1_case(tebd_input_mode="strip", use_econf_tebd=True),
)


@parameterized_cases(*DPA1_CURATED_CASES)
class TestDPA1(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    mixed_types = True
    skip_pd = not INSTALLED_PD
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT

    tf_class = DescrptDPA1TF
    tf2_class = DescrptDPA1TF2
    dp_class = DescrptDPA1DP
    pt_class = DescrptDPA1PT
    pt_expt_class = DescrptDPA1PTExpt
    pd_class = DescrptDPA1PD
    jax_class = DescriptorDPA1JAX
    array_api_strict_class = DescriptorDPA1Strict
    args = descrpt_se_atten_args().append(Argument("ntypes", int, optional=False))

    @property
    def skip_tf(self) -> bool:
        data = self.data
        return (
            not INSTALLED_TF
            or data["env_protection"] != 0.0
            or data["smooth_type_embedding"]
            or not data["normalize"]
            or data["temperature"] != 1.0
            or (data["type_one_side"] and data["tebd_input_mode"] == "strip")
        )

    @property
    def data(self) -> dict:
        (
            tebd_dim,
            tebd_input_mode,
            resnet_dt,
            type_one_side,
            attn,
            attn_layer,
            attn_dotr,
            excluded_types,
            env_protection,
            set_davg_zero,
            scaling_factor,
            normalize,
            temperature,
            ln_eps,
            smooth_type_embedding,
            concat_output_tebd,
            precision,
            use_econf_tebd,
            use_tebd_bias,
        ) = self.param
        return {
            "sel": [10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "ntypes": self.ntypes,
            "axis_neuron": 3,
            "tebd_dim": tebd_dim,
            "tebd_input_mode": tebd_input_mode,
            "attn": attn,
            "attn_layer": attn_layer,
            "attn_dotr": attn_dotr,
            "attn_mask": False,
            "scaling_factor": scaling_factor,
            "normalize": normalize,
            "temperature": temperature,
            "ln_eps": ln_eps,
            "concat_output_tebd": concat_output_tebd,
            "resnet_dt": resnet_dt,
            "type_one_side": type_one_side,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "set_davg_zero": set_davg_zero,
            "smooth_type_embedding": smooth_type_embedding,
            "use_econf_tebd": use_econf_tebd,
            "use_tebd_bias": use_tebd_bias,
            "type_map": ["O", "H"] if use_econf_tebd else None,
            "seed": 1145141919810,
            "trainable": False,
            "activation_function": "relu",
        }

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])
