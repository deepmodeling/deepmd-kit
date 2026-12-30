# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2DP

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
    from deepmd.pt.model.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2PT
else:
    DescrptDPA2PT = None

if INSTALLED_JAX:
    from deepmd.jax.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2JAX
else:
    DescrptDPA2JAX = None

if INSTALLED_PD:
    from deepmd.pd.model.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2PD
else:
    DescrptDPA2PD = None

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2PTExpt
else:
    DescrptDPA2PTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2Strict
else:
    DescrptDPA2Strict = None

# not implemented
DescrptDPA2TF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2TF2
else:
    DescrptDPA2TF2 = None

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.utils.argcheck import (
    descrpt_dpa2_args,
)

DPA2_CASE_FIELDS = (
    "repinit_tebd_input_mode",
    "repinit_set_davg_zero",
    "repinit_type_one_side",
    "repinit_use_three_body",
    "repformer_direct_dist",
    "repformer_update_g1_has_conv",
    "repformer_update_g1_has_drrd",
    "repformer_update_g1_has_grrg",
    "repformer_update_g1_has_attn",
    "repformer_update_g2_has_g1g1",
    "repformer_update_g2_has_attn",
    "repformer_update_h2",
    "repformer_attn2_has_gate",
    "repformer_update_style",
    "repformer_update_residual_init",
    "repformer_set_davg_zero",
    "repformer_trainable_ln",
    "repformer_ln_eps",
    "repformer_use_sqrt_nnei",
    "repformer_g1_out_conv",
    "repformer_g1_out_mlp",
    "smooth",
    "exclude_types",
    "precision",
    "add_tebd_to_repinit_out",
    "use_econf_tebd",
    "use_tebd_bias",
)


DPA2_BASELINE_CASE = {
    "repinit_tebd_input_mode": "concat",
    "repinit_set_davg_zero": True,
    "repinit_type_one_side": False,
    "repinit_use_three_body": True,
    "repformer_direct_dist": True,
    "repformer_update_g1_has_conv": True,
    "repformer_update_g1_has_drrd": True,
    "repformer_update_g1_has_grrg": True,
    "repformer_update_g1_has_attn": True,
    "repformer_update_g2_has_g1g1": True,
    "repformer_update_g2_has_attn": True,
    "repformer_update_h2": False,
    "repformer_attn2_has_gate": True,
    "repformer_update_style": "res_avg",
    "repformer_update_residual_init": "norm",
    "repformer_set_davg_zero": True,
    "repformer_trainable_ln": True,
    "repformer_ln_eps": 1e-5,
    "repformer_use_sqrt_nnei": True,
    "repformer_g1_out_conv": True,
    "repformer_g1_out_mlp": True,
    "smooth": True,
    "exclude_types": [],
    "precision": "float64",
    "add_tebd_to_repinit_out": True,
    "use_econf_tebd": False,
    "use_tebd_bias": False,
}


def dpa2_case(**overrides: Any) -> tuple:
    case = DPA2_BASELINE_CASE | overrides
    return tuple(case[field] for field in DPA2_CASE_FIELDS)


DPA2_CURATED_CASES = (
    # Baseline coverage.
    dpa2_case(),
    # Alternate repinit embedding path.
    dpa2_case(repinit_tebd_input_mode="strip"),
    # repinit / repformer structural toggles.
    dpa2_case(repinit_use_three_body=False),
    # Keep direct_dist and update_g1_has_conv named explicitly: a historical
    # tuple/unpack mismatch could silently swap these booleans when raw tuples
    # were edited, so curated cases must spell out which branch is changing.
    dpa2_case(repformer_direct_dist=False),
    dpa2_case(repformer_update_style="res_residual"),
    dpa2_case(repformer_update_residual_init="const"),
    # Descriptor-level toggles.
    dpa2_case(smooth=False),
    dpa2_case(exclude_types=[[0, 1]]),
    dpa2_case(add_tebd_to_repinit_out=False),
    # econf-specific coverage, including one mixed high-risk combination.
    dpa2_case(use_econf_tebd=True),
    dpa2_case(
        repinit_tebd_input_mode="strip",
        repformer_direct_dist=False,
        repformer_update_style="res_residual",
        repformer_update_residual_init="const",
        smooth=False,
        exclude_types=[[0, 1]],
        add_tebd_to_repinit_out=False,
        use_econf_tebd=True,
    ),
)


@parameterized_cases(*DPA2_CURATED_CASES)
class TestDPA2(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    mixed_types = True
    atol = 1e-6
    skip_tf = True

    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_pt_expt = not INSTALLED_PT_EXPT
    skip_tf2 = not INSTALLED_TF2
    tf_class = DescrptDPA2TF
    tf2_class = DescrptDPA2TF2
    dp_class = DescrptDPA2DP
    pt_class = DescrptDPA2PT
    pt_expt_class = DescrptDPA2PTExpt
    pd_class = DescrptDPA2PD
    jax_class = DescrptDPA2JAX
    array_api_strict_class = DescrptDPA2Strict
    args = descrpt_dpa2_args().append(Argument("ntypes", int, optional=False))

    @property
    def skip_pd(self) -> bool:
        return not INSTALLED_PD or self.data["precision"] == "bfloat16"

    @property
    def data(self) -> dict:
        (
            repinit_tebd_input_mode,
            repinit_set_davg_zero,
            repinit_type_one_side,
            repinit_use_three_body,
            repformer_direct_dist,
            repformer_update_g1_has_conv,
            repformer_update_g1_has_drrd,
            repformer_update_g1_has_grrg,
            repformer_update_g1_has_attn,
            repformer_update_g2_has_g1g1,
            repformer_update_g2_has_attn,
            repformer_update_h2,
            repformer_attn2_has_gate,
            repformer_update_style,
            repformer_update_residual_init,
            repformer_set_davg_zero,
            repformer_trainable_ln,
            repformer_ln_eps,
            repformer_use_sqrt_nnei,
            repformer_g1_out_conv,
            repformer_g1_out_mlp,
            smooth,
            exclude_types,
            precision,
            add_tebd_to_repinit_out,
            use_econf_tebd,
            use_tebd_bias,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            # kwargs for repinit
            "repinit": RepinitArgs(
                **{
                    "rcut": 6.00,
                    "rcut_smth": 5.80,
                    "nsel": 10,
                    "neuron": [6, 12, 24],
                    "axis_neuron": 3,
                    "tebd_dim": 4,
                    "tebd_input_mode": repinit_tebd_input_mode,
                    "set_davg_zero": repinit_set_davg_zero,
                    "activation_function": "relu",
                    "type_one_side": repinit_type_one_side,
                    "use_three_body": repinit_use_three_body,
                    "three_body_sel": 8,
                    "three_body_rcut": 4.0,
                    "three_body_rcut_smth": 3.5,
                }
            ),
            # kwargs for repformer
            "repformer": RepformerArgs(
                **{
                    "rcut": 4.00,
                    "rcut_smth": 3.50,
                    "nsel": 8,
                    "nlayers": 3,
                    "g1_dim": 20,
                    "g2_dim": 10,
                    "axis_neuron": 3,
                    "direct_dist": repformer_direct_dist,
                    "update_g1_has_conv": repformer_update_g1_has_conv,
                    "update_g1_has_drrd": repformer_update_g1_has_drrd,
                    "update_g1_has_grrg": repformer_update_g1_has_grrg,
                    "update_g1_has_attn": repformer_update_g1_has_attn,
                    "update_g2_has_g1g1": repformer_update_g2_has_g1g1,
                    "update_g2_has_attn": repformer_update_g2_has_attn,
                    "update_h2": repformer_update_h2,
                    "attn1_hidden": 12,
                    "attn1_nhead": 2,
                    "attn2_hidden": 10,
                    "attn2_nhead": 2,
                    "attn2_has_gate": repformer_attn2_has_gate,
                    "activation_function": "relu",
                    "update_style": repformer_update_style,
                    "update_residual": 0.001,
                    "update_residual_init": repformer_update_residual_init,
                    "set_davg_zero": repformer_set_davg_zero,
                    "trainable_ln": repformer_trainable_ln,
                    "ln_eps": repformer_ln_eps,
                    "use_sqrt_nnei": repformer_use_sqrt_nnei,
                    "g1_out_conv": repformer_g1_out_conv,
                    "g1_out_mlp": repformer_g1_out_mlp,
                }
            ),
            # kwargs for descriptor
            "concat_output_tebd": True,
            "precision": precision,
            "smooth": smooth,
            "exclude_types": exclude_types,
            "env_protection": 0.0,
            "trainable": False,
            "use_econf_tebd": use_econf_tebd,
            "use_tebd_bias": use_tebd_bias,
            "type_map": ["O", "H"] if use_econf_tebd else None,
            "add_tebd_to_repinit_out": add_tebd_to_repinit_out,
        }
