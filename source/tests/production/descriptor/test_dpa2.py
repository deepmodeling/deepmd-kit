# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.utils.citation import (
    model_citation_keys,
)

from ...seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
    NSEL,
    NTYPES,
    RCUT,
    RCUT_SMTH,
    check_compression,
    check_consistency,
    check_export,
    check_gradients,
    set_statistics,
)


def _descriptor(
    precision: str,
    *,
    mode: str = "concat",
    conv: bool = True,
    drrd: bool = True,
    grrg: bool = True,
    attention: bool = True,
    style: str = "res_avg",
    econf: bool = False,
    split_g1: bool = True,
) -> DescrptDPA2:
    repinit = RepinitArgs(
        rcut=RCUT,
        rcut_smth=RCUT_SMTH,
        nsel=[NSEL],
        tebd_input_mode=mode,
        set_davg_zero=True,
    )
    repformer = RepformerArgs(
        rcut=RCUT / 2,
        rcut_smth=RCUT_SMTH,
        nsel=NSEL // 2,
        nlayers=3,
        g1_dim=20,
        g2_dim=10,
        axis_neuron=4,
        update_g1_has_conv=conv,
        update_g1_has_drrd=drrd,
        update_g1_has_grrg=grrg,
        update_g1_has_attn=False,
        update_g2_has_g1g1=False,
        update_g2_has_attn=attention,
        update_h2=False,
        attn1_hidden=20,
        attn1_nhead=2,
        attn2_hidden=10,
        attn2_nhead=2,
        attn2_has_gate=True,
        update_style=style,
        set_davg_zero=True,
        use_sqrt_nnei=split_g1,
        g1_out_conv=split_g1,
        g1_out_mlp=split_g1,
    )
    return DescrptDPA2(
        NTYPES,
        repinit=repinit,
        repformer=repformer,
        smooth=True,
        add_tebd_to_repinit_out=False,
        precision=precision,
        use_econf_tebd=econf,
        type_map=["O", "H"] if econf else None,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)


@pytest.mark.parametrize(
    ("mode", "conv", "drrd", "grrg", "attention", "style", "econf", "split_g1"),
    [
        ("concat", True, True, True, True, "res_avg", False, True),
        ("concat", False, False, False, False, "res_residual", True, False),
        ("concat", True, True, False, False, "res_avg", True, True),
        ("concat", False, False, True, True, "res_residual", False, False),
        ("strip", True, False, False, True, "res_avg", True, False),
        ("strip", False, True, True, False, "res_residual", False, True),
        ("strip", True, False, True, False, "res_residual", True, True),
        ("strip", False, True, False, True, "res_avg", False, False),
    ],
)
def test_consistency(
    mode: str,
    conv: bool,
    drrd: bool,
    grrg: bool,
    attention: bool,
    style: str,
    econf: bool,
    split_g1: bool,
) -> None:
    descriptor = _descriptor(
        "float64",
        mode=mode,
        conv=conv,
        drrd=drrd,
        grrg=grrg,
        attention=attention,
        style=style,
        econf=econf,
        split_g1=split_g1,
    )
    check_consistency(descriptor, atol=1e-8)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(prec: str) -> None:
    check_export(_descriptor(prec), prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_compressed_forward(prec: str) -> None:
    descriptor = _descriptor(prec, mode="strip")
    set_statistics(descriptor)
    references = model_citation_keys({"descriptor": descriptor.serialize()})
    assert references == ["Zhang_npjComputMater_2024_v10_p293"]
    check_compression(descriptor, prec, atol=1e-5 if prec == "float32" else 1e-10)
    assert model_citation_keys({"descriptor": descriptor.serialize()}) == references


def test_make_fx() -> None:
    descriptor = _descriptor("float64")
    set_statistics(descriptor)
    check_gradients(descriptor, atol=1e-8)


def test_has_message_passing_across_ranks() -> None:
    """DPA2's repformer always passes ``g1`` in ``[nb, nall, n_dim]``
    layout (no ``use_loc_mapping`` opt-out exists), so cross-rank
    message passing is always required for multi-rank deployment.
    """
    import copy

    from deepmd.dpmodel.model.model import (
        get_model,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa2",
            "repinit": {
                "rcut": 6.0,
                "rcut_smth": 2.0,
                "nsel": 20,
                "neuron": [2, 4],
                "axis_neuron": 4,
                "tebd_dim": 8,
                "tebd_input_mode": "concat",
                "set_davg_zero": True,
                "type_one_side": True,
                "use_three_body": False,
            },
            "repformer": {
                "rcut": 3.0,
                "rcut_smth": 1.5,
                "nsel": 10,
                "nlayers": 1,
                "g1_dim": 8,
                "g2_dim": 5,
                "axis_neuron": 4,
                "update_g1_has_conv": True,
                "update_g1_has_drrd": True,
                "update_g1_has_grrg": True,
                "update_g2_has_attn": True,
                "attn1_hidden": 8,
                "attn1_nhead": 2,
                "attn2_hidden": 5,
                "attn2_nhead": 1,
                "update_style": "res_avg",
                "set_davg_zero": True,
            },
            "concat_output_tebd": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [4, 4], "resnet_dt": True, "seed": 1},
    }
    desc = get_model(copy.deepcopy(config)).atomic_model.descriptor
    assert desc.has_message_passing() is True
    assert desc.has_message_passing_across_ranks() is True
