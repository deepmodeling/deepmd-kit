# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2DP
from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)

from ...support.descriptor_parity import (
    DescriptorTest,
)
from ...support.parameterized import (
    parameterized_cases,
)
from ...support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.descriptors.dpa2 import DescrptDPA2 as DescrptDPA2Torch
else:
    DescrptDPA2Torch = None


@parameterized_cases(
    ({}, {}, {}),
    ({"use_three_body": False}, {"direct_dist": False}, {"use_econf_tebd": True}),
    (
        {"tebd_input_mode": "strip"},
        {"update_style": "res_residual", "update_residual_init": "const"},
        {
            "smooth": False,
            "trainable": True,
            "exclude_types": [[0, 1]],
            "add_tebd_to_repinit_out": False,
            "use_econf_tebd": True,
        },
    ),
)
class TestDPA2(DescriptorTest, unittest.TestCase):
    """Check both local embeddings and distinct message update equations."""

    mixed_types = True
    atol = 1e-6
    dp_class = DescrptDPA2DP
    torch_class = DescrptDPA2Torch

    @property
    def data(self) -> dict:
        initialization, updates, embedding = self.param
        repinit = {
            "rcut": 6.0,
            "rcut_smth": 5.8,
            "nsel": 10,
            "neuron": [6, 12, 24],
            "axis_neuron": 3,
            "tebd_dim": 4,
            "tebd_input_mode": "concat",
            "set_davg_zero": True,
            "activation_function": "relu",
            "type_one_side": False,
            "use_three_body": True,
            "three_body_sel": 8,
            "three_body_rcut": 4.0,
            "three_body_rcut_smth": 3.5,
        }
        repformer = {
            "rcut": 4.0,
            "rcut_smth": 3.5,
            "nsel": 8,
            "nlayers": 3,
            "g1_dim": 20,
            "g2_dim": 10,
            "axis_neuron": 3,
            "direct_dist": True,
            "update_g1_has_conv": True,
            "update_g1_has_drrd": True,
            "update_g1_has_grrg": True,
            "update_g1_has_attn": True,
            "update_g2_has_g1g1": True,
            "update_g2_has_attn": True,
            "update_h2": False,
            "attn1_hidden": 12,
            "attn1_nhead": 2,
            "attn2_hidden": 10,
            "attn2_nhead": 2,
            "attn2_has_gate": True,
            "activation_function": "relu",
            "update_style": "res_avg",
            "update_residual": 0.001,
            "update_residual_init": "norm",
            "set_davg_zero": True,
            "trainable_ln": True,
            "ln_eps": 1e-5,
            "use_sqrt_nnei": True,
            "g1_out_conv": True,
            "g1_out_mlp": True,
        }
        return {
            "ntypes": self.ntypes,
            "repinit": RepinitArgs(**(repinit | initialization)),
            "repformer": RepformerArgs(**(repformer | updates)),
            "concat_output_tebd": True,
            "precision": "float64",
            "smooth": True,
            "trainable": False,
            "seed": 20240217,
            "type_map": ["O", "H"] if embedding.get("use_econf_tebd") else None,
            "add_tebd_to_repinit_out": True,
            **embedding,
        }
