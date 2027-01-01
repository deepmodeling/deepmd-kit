# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdDP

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
    from deepmd.pt.model.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdPT
else:
    DescrptSeTTebdPT = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.se_t_tebd import (
        DescrptSeTTebd as DescrptSeTTebdPTExpt,
    )
else:
    DescrptSeTTebdPTExpt = None
DescrptSeTTebdTF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdTF2
else:
    DescrptSeTTebdTF2 = None
if INSTALLED_JAX:
    from deepmd.jax.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdJAX
else:
    DescrptSeTTebdJAX = None
if INSTALLED_PD:
    from deepmd.pd.model.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdPD
else:
    DescrptSeTTebdPD = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.se_t_tebd import (
        DescrptSeTTebd as DescrptSeTTebdStrict,
    )
else:
    DescrptSeTTebdStrict = None
from deepmd.utils.argcheck import (
    descrpt_se_e3_tebd_args,
)

SE_T_TEBD_CASE_FIELDS = (
    "tebd_dim",
    "tebd_input_mode",
    "resnet_dt",
    "excluded_types",
    "env_protection",
    "set_davg_zero",
    "smooth",
    "concat_output_tebd",
    "precision",
    "use_econf_tebd",
    "use_tebd_bias",
)

SE_T_TEBD_BASELINE_CASE = {
    "tebd_dim": 4,
    "tebd_input_mode": "strip",
    "resnet_dt": True,
    "excluded_types": [],
    "env_protection": 0.0,
    "set_davg_zero": True,
    "smooth": True,
    "concat_output_tebd": True,
    "precision": "float64",
    "use_econf_tebd": True,
    "use_tebd_bias": False,
}


def se_t_tebd_case(**overrides: Any) -> tuple:
    case = SE_T_TEBD_BASELINE_CASE | overrides
    return tuple(case[field] for field in SE_T_TEBD_CASE_FIELDS)


SE_T_TEBD_CURATED_CASES = (
    se_t_tebd_case(),
    se_t_tebd_case(excluded_types=[[0, 1]]),
    se_t_tebd_case(set_davg_zero=False),
    se_t_tebd_case(smooth=False),
    se_t_tebd_case(use_econf_tebd=False),
    se_t_tebd_case(use_tebd_bias=True),
    se_t_tebd_case(
        excluded_types=[[0, 1]],
        set_davg_zero=False,
        smooth=False,
        use_econf_tebd=False,
        use_tebd_bias=True,
    ),
)


@parameterized_cases(*SE_T_TEBD_CURATED_CASES)
class TestSeTTebd(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    mixed_types = True
    skip_tf = True
    skip_pd = not INSTALLED_PD
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_tf2 = not INSTALLED_TF2
    tf_class = DescrptSeTTebdTF
    tf2_class = DescrptSeTTebdTF2
    dp_class = DescrptSeTTebdDP
    pt_class = DescrptSeTTebdPT
    pt_expt_class = DescrptSeTTebdPTExpt
    pd_class = DescrptSeTTebdPD
    jax_class = DescrptSeTTebdJAX
    array_api_strict_class = DescrptSeTTebdStrict
    args = descrpt_se_e3_tebd_args().append(Argument("ntypes", int, optional=False))

    @property
    def data(self) -> dict:
        (
            tebd_dim,
            tebd_input_mode,
            resnet_dt,
            excluded_types,
            env_protection,
            set_davg_zero,
            smooth,
            concat_output_tebd,
            precision,
            use_econf_tebd,
            use_tebd_bias,
        ) = self.param
        return {
            "sel": [10],
            "rcut_smth": 3.50,
            "rcut": 4.00,
            "neuron": [2, 4, 8],
            "ntypes": self.ntypes,
            "tebd_dim": tebd_dim,
            "tebd_input_mode": tebd_input_mode,
            "concat_output_tebd": concat_output_tebd,
            "resnet_dt": resnet_dt,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "set_davg_zero": set_davg_zero,
            "smooth": smooth,
            "use_econf_tebd": use_econf_tebd,
            "use_tebd_bias": use_tebd_bias,
            "type_map": ["O", "H"] if use_econf_tebd else None,
            "seed": 1145141919810,
            "activation_function": "relu",
        }
