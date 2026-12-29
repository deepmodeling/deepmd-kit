# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np
from dargs import (
    Argument,
)

from deepmd.dpmodel.descriptor.se_atten_v2 import DescrptSeAttenV2 as DescrptSeAttenV2DP

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_JAX,
    INSTALLED_PD,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF2,
    parameterized_cases,
)
from .common import (
    DescriptorAPITest,
    DescriptorTest,
)

if INSTALLED_PT:
    from deepmd.pt.model.descriptor.se_atten_v2 import (
        DescrptSeAttenV2 as DescrptSeAttenV2PT,
    )
else:
    DescrptSeAttenV2PT = None
if INSTALLED_JAX:
    from deepmd.jax.descriptor.se_atten_v2 import (
        DescrptSeAttenV2 as DescrptSeAttenV2JAX,
    )
else:
    DescrptSeAttenV2JAX = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.se_atten_v2 import (
        DescrptSeAttenV2 as DescrptSeAttenV2Strict,
    )
else:
    DescrptSeAttenV2Strict = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.se_atten_v2 import (
        DescrptSeAttenV2 as DescrptSeAttenV2PTExpt,
    )
else:
    DescrptSeAttenV2PTExpt = None
if INSTALLED_PD:
    from deepmd.pd.model.descriptor.se_atten_v2 import (
        DescrptSeAttenV2 as DescrptSeAttenV2PD,
    )
else:
    DescrptSeAttenV2PD = None
DescrptSeAttenV2TF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.se_atten_v2 import (
        DescrptSeAttenV2 as DescrptSeAttenV2TF2,
    )
else:
    DescrptSeAttenV2TF2 = None
from deepmd.utils.argcheck import (
    descrpt_se_atten_args,
)

SE_ATTEN_V2_CASE_FIELDS = (
    "tebd_dim",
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
    "concat_output_tebd",
    "precision",
    "use_econf_tebd",
    "use_tebd_bias",
)

SE_ATTEN_V2_BASELINE_CASE = {
    "tebd_dim": 4,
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
    "temperature": None,
    "ln_eps": 1e-5,
    "concat_output_tebd": True,
    "precision": "float64",
    "use_econf_tebd": True,
    "use_tebd_bias": False,
}


def se_atten_v2_case(**overrides: Any) -> tuple:
    case = SE_ATTEN_V2_BASELINE_CASE | overrides
    return tuple(case[field] for field in SE_ATTEN_V2_CASE_FIELDS)


SE_ATTEN_V2_CURATED_CASES = (
    se_atten_v2_case(),
    se_atten_v2_case(type_one_side=False),
    se_atten_v2_case(attn_layer=0, attn_dotr=False, normalize=False),
    se_atten_v2_case(attn_dotr=False),
    se_atten_v2_case(excluded_types=[[0, 1]]),
    se_atten_v2_case(set_davg_zero=False),
    se_atten_v2_case(normalize=False),
    se_atten_v2_case(temperature=1.0),
    se_atten_v2_case(use_econf_tebd=False),
    se_atten_v2_case(
        type_one_side=False,
        attn_dotr=False,
        excluded_types=[[0, 1]],
        set_davg_zero=False,
        normalize=False,
        temperature=1.0,
        use_econf_tebd=False,
    ),
)


@parameterized_cases(*SE_ATTEN_V2_CURATED_CASES)
class TestSeAttenV2(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    mixed_types = True
    skip_pd = not INSTALLED_PD
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_tf = True
    tf_class = DescrptSeAttenV2TF
    tf2_class = DescrptSeAttenV2TF2
    dp_class = DescrptSeAttenV2DP
    pt_class = DescrptSeAttenV2PT
    pt_expt_class = DescrptSeAttenV2PTExpt
    jax_class = DescrptSeAttenV2JAX
    array_api_strict_class = DescrptSeAttenV2Strict
    pd_class = DescrptSeAttenV2PD
    args = descrpt_se_atten_args().append(Argument("ntypes", int, optional=False))

    @property
    def data(self) -> dict:
        (
            tebd_dim,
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
            "use_econf_tebd": use_econf_tebd,
            "use_tebd_bias": use_tebd_bias,
            "type_map": ["O", "H"] if use_econf_tebd else None,
            "seed": 1145141919810,
            "activation_function": "relu",
        }

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])
