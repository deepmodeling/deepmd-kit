# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.execution.descriptors.dpa2 import (
    DescrptDPA2,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.seed import (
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
    "options",
    [
        pytest.param({}, id="default"),
        pytest.param(
            {
                "conv": False,
                "drrd": False,
                "grrg": False,
                "attention": False,
                "style": "res_residual",
                "econf": True,
                "split_g1": False,
            },
            id="residual-no-updates",
        ),
        pytest.param(
            {
                "mode": "strip",
                "drrd": False,
                "grrg": False,
                "econf": True,
                "split_g1": False,
            },
            id="strip-attention",
        ),
        pytest.param(
            {
                "mode": "strip",
                "conv": False,
                "attention": False,
                "style": "res_residual",
            },
            id="strip-distances",
        ),
        pytest.param(
            {
                "mode": "strip",
                "drrd": False,
                "attention": False,
                "style": "res_residual",
                "econf": True,
            },
            id="strip-convolution",
        ),
        pytest.param(
            {"mode": "strip", "conv": False, "grrg": False, "split_g1": False},
            id="strip-joint",
        ),
        pytest.param(
            {"drrd": False, "grrg": False, "style": "res_residual"},
            id="no-symmetrization-residual",
        ),
        pytest.param(
            {"conv": False, "drrd": False, "grrg": False, "attention": False},
            id="self-mlp-only",
        ),
    ],
)
def test_consistency(options: dict) -> None:
    descriptor = _descriptor("float64", **options)
    if (
        not options.get("drrd", True)
        and not options.get("grrg", True)
        and options.get("split_g1", True)
    ):
        assert all(layer.linear1 is None for layer in descriptor.repformers.layers)
    check_consistency(descriptor, atol=1e-8)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(prec: str) -> None:
    check_export(_descriptor(prec), prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_compressed_forward(prec: str) -> None:
    descriptor = _descriptor(prec, mode="strip")
    set_statistics(descriptor)
    assert descriptor.serialize()["type"] == "dpa2"
    check_compression(descriptor, prec, atol=1e-5 if prec == "float32" else 1e-10)
    assert descriptor.serialize()["type"] == "dpa2"


def test_make_fx() -> None:
    descriptor = _descriptor("float64")
    set_statistics(descriptor)
    check_gradients(descriptor, atol=1e-8)
