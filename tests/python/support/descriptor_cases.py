# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor inputs shared by component, atomic and full-model checks."""

from types import (
    ModuleType,
)
from typing import (
    Any,
)

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)

from ...cases.seed import (
    GLOBAL_SEED,
)
from .descriptor_checks import (
    DescriptorTestCase,
)


def _inputs(type_map: list[str]) -> dict[str, Any]:
    return {
        "ntypes": len(type_map),
        "type_map": type_map,
        "seed": GLOBAL_SEED,
        "precision": "float64",
        "env_protection": 0.0,
        "exclude_types": [],
    }


def se_slots(
    rcut: float, rcut_smth: float, sel: list[int], type_map: list[str]
) -> dict:
    return {
        **_inputs(type_map),
        "rcut": rcut,
        "rcut_smth": rcut_smth,
        "sel": sel,
        "resnet_dt": False,
    }


def se_pair(
    rcut: float,
    rcut_smth: float,
    sel: list[int],
    type_map: list[str],
    **options: Any,
) -> dict:
    """Both angular and radial pair descriptors use per-type neighbor quotas."""
    return {
        **se_slots(rcut, rcut_smth, sel, type_map),
        "type_one_side": True,
        **options,
    }


def _embedded(
    rcut: float, rcut_smth: float, sel: int | list[int], type_map: list[str]
) -> dict:
    return {
        **_inputs(type_map),
        "rcut": rcut,
        "rcut_smth": rcut_smth,
        "sel": sel,
        "tebd_dim": 4,
        "tebd_input_mode": "concat",
        "concat_output_tebd": True,
        "resnet_dt": True,
        "set_davg_zero": False,
        "use_econf_tebd": False,
        "use_tebd_bias": False,
    }


def se_triplet_tebd(
    rcut: float,
    rcut_smth: float,
    sel: int | list[int],
    type_map: list[str],
    **options: Any,
) -> dict:
    return {
        **_embedded(rcut, rcut_smth, sel, type_map),
        "smooth": True,
        **options,
    }


def dpa1(
    rcut: float,
    rcut_smth: float,
    sel: int | list[int],
    type_map: list[str],
    **options: Any,
) -> dict:
    return {
        **_embedded(rcut, rcut_smth, sel, type_map),
        "attn": 20,
        "attn_layer": 0,
        "attn_dotr": True,
        "attn_mask": False,
        "scaling_factor": 1.0,
        "normalize": True,
        "temperature": None,
        "ln_eps": 1e-5,
        "type_one_side": False,
        "smooth_type_embedding": True,
        **options,
    }


def dpa2(
    rcut: float,
    rcut_smth: float,
    sel: list[int],
    type_map: list[str],
    *,
    repinit_tebd_input_mode: str = "concat",
    repinit_use_three_body: bool = True,
    **options: Any,
) -> dict:
    nsel = sum(sel)
    return {
        **_inputs(type_map),
        "repinit": RepinitArgs(
            rcut=rcut,
            rcut_smth=rcut_smth,
            nsel=nsel,
            neuron=[6, 12, 24],
            axis_neuron=3,
            tebd_dim=4,
            tebd_input_mode=repinit_tebd_input_mode,
            set_davg_zero=True,
            activation_function="tanh",
            type_one_side=False,
            use_three_body=repinit_use_three_body,
            three_body_sel=min(nsel // 2, 10),
            three_body_rcut=rcut / 2,
            three_body_rcut_smth=rcut_smth / 2,
        ),
        "repformer": RepformerArgs(
            rcut=rcut / 2,
            rcut_smth=rcut_smth / 2,
            nsel=nsel // 2,
            nlayers=3,
            g1_dim=20,
            g2_dim=10,
            axis_neuron=3,
            direct_dist=False,
            update_g1_has_conv=True,
            update_g1_has_drrd=True,
            update_g1_has_grrg=True,
            update_g1_has_attn=True,
            update_g2_has_g1g1=True,
            update_g2_has_attn=True,
            update_h2=False,
            attn1_hidden=12,
            attn1_nhead=2,
            attn2_hidden=10,
            attn2_nhead=2,
            attn2_has_gate=True,
            activation_function="tanh",
            update_style="res_avg",
            update_residual=0.001,
            update_residual_init="norm",
            set_davg_zero=True,
            trainable_ln=True,
            ln_eps=1e-5,
            use_sqrt_nnei=True,
            g1_out_conv=True,
            g1_out_mlp=True,
        ),
        "concat_output_tebd": True,
        "smooth": True,
        "trainable": True,
        "use_econf_tebd": False,
        "use_tebd_bias": False,
        "add_tebd_to_repinit_out": True,
        **options,
    }


def dpa3(
    rcut: float,
    rcut_smth: float,
    sel: list[int],
    type_map: list[str],
    *,
    use_dynamic_sel: bool = True,
    **options: Any,
) -> dict:
    """Use an exponential switch of unit width and a half-range angle graph."""
    nsel = sum(sel)
    return {
        **_inputs(type_map),
        "repflow": RepFlowArgs(
            n_dim=20,
            e_dim=10,
            a_dim=8,
            nlayers=2,
            e_rcut=rcut,
            e_rcut_smth=rcut - 1.0,
            e_sel=nsel,
            a_rcut=rcut / 2,
            a_rcut_smth=(rcut - 1.0) / 2,
            a_sel=nsel // 4,
            a_compress_rate=1,
            a_compress_e_rate=2,
            a_compress_use_split=True,
            optim_update=True,
            use_exp_switch=True,
            smooth_edge_update=True,
            edge_init_use_dist=True,
            fix_stat_std=0.3,
            n_multi_edge_message=1,
            axis_neuron=2,
            use_dynamic_sel=use_dynamic_sel,
            sel_reduce_factor=1.0,
            update_angle=True,
            update_style="res_residual",
            update_residual=0.1,
            update_residual_init="const",
        ),
        "concat_output_tebd": False,
        "activation_function": "silu",
        "trainable": True,
        "use_econf_tebd": False,
        "use_tebd_bias": False,
        "use_loc_mapping": True,
        "add_chg_spin_ebd": False,
        "default_chg_spin": None,
        **options,
    }


def hybrid(rcut: float, rcut_smth: float, sel: list[int], type_map: list[str]) -> dict:
    pair = se_pair(rcut, rcut_smth, sel, type_map)
    attention = dpa1(rcut, rcut_smth, sum(sel), type_map)
    return {"list": [{"type": "se_e2_a", **pair}, {"type": "dpa1", **attention}]}


def hybrid_attention(
    rcut: float, rcut_smth: float, sel: list[int], type_map: list[str]
) -> dict:
    """Combine mixed-type descriptors with and without message passing."""
    attention = dpa1(rcut, rcut_smth, sum(sel), type_map)
    message = dpa2(rcut, rcut_smth, sel, type_map, repinit_use_three_body=False)
    return {"list": [{"type": "dpa1", **attention}, {"type": "dpa2", **message}]}


def hybrid_triplet(
    rcut: float,
    rcut_smth: float,
    sel: list[int],
    type_map: list[str],
    **options: Any,
) -> dict:
    attention = dpa1(rcut, rcut_smth, sum(sel), type_map, **options)
    triplet = se_triplet_tebd(
        rcut / 2, rcut_smth / 2, min(sum(sel) // 2, 10), type_map, **options
    )
    return {"list": [{"type": "dpa1", **attention}, {"type": "se_e3_tebd", **triplet}]}


def descriptor_cases(descriptor: ModuleType) -> tuple:
    """Pair each descriptor with the inputs exercising its neighborhood."""
    return (
        (se_pair, descriptor.DescrptSeA),
        (se_pair, descriptor.DescrptSeR),
        (se_slots, descriptor.DescrptSeT),
        (se_triplet_tebd, descriptor.DescrptSeTTebd),
        (dpa1, descriptor.DescrptDPA1),
        (dpa2, descriptor.DescrptDPA2),
        (dpa3, descriptor.DescrptDPA3),
        (hybrid, descriptor.DescrptHybrid),
        (hybrid_attention, descriptor.DescrptHybrid),
        (hybrid_triplet, descriptor.DescrptHybrid),
    )


class DescriptorTest(DescriptorTestCase):
    def setUp(self) -> None:
        super().setUp()
        params, self.module_class = self.param[0]
        self.input_dict = params(self.rcut, self.rcut_smth, self.sel, ["O", "H"])
        self.module = self.module_class(**self.input_dict)
