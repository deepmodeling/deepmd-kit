# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from deepmd.pt_expt.descriptor.se_atten_v2 import (
    DescrptSeAttenV2,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
    NSEL,
    NTYPES,
    RCUT,
    RCUT_SMTH,
    check_attention_compression,
    check_consistency,
    check_export,
    check_gradients,
    set_statistics,
)


def test_frozen_degree_gain_remains_frozen_after_deserialization() -> None:
    descriptor = DescrptSeAttenV2(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        lmax=4,
        attn_layer=0,
        trainable=False,
        precision="float64",
        seed=GLOBAL_SEED,
    )
    restored = DescrptSeAttenV2.deserialize(descriptor.serialize())
    assert restored.se_atten.trainable is False
    assert not any(parameter.requires_grad for parameter in restored.parameters())


def test_compressed_state_round_trip() -> None:
    """The task neighborhood and frozen table ownership survive reloads."""
    descriptor = DescrptSeAttenV2(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=0,
        neuron=[8, 16],
        seed=GLOBAL_SEED,
    ).eval()
    descriptor.enable_compression(0.5)
    assert descriptor.uses_graph_lower()
    restored = DescrptSeAttenV2.deserialize(descriptor.serialize())
    assert restored.state_dict().keys() == descriptor.state_dict().keys()
    assert not restored.compress_data[0].requires_grad
    assert not restored.compress_info[0].requires_grad
    descriptor.disable_graph_lower()
    restored.load_state_dict(descriptor.state_dict())
    assert not restored.uses_graph_lower()
    restored = DescrptSeAttenV2.deserialize(descriptor.serialize())
    assert not restored.uses_graph_lower()


@pytest.mark.parametrize("resnet_dt", [False, True])
@pytest.mark.parametrize("one_side", [False, True])
@pytest.mark.parametrize("econf", [False, True])
def test_consistency(resnet_dt: bool, one_side: bool, econf: bool) -> None:
    descriptor = DescrptSeAttenV2(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision="float64",
        resnet_dt=resnet_dt,
        type_one_side=one_side,
        use_econf_tebd=econf,
        type_map=["O", "H"] if econf else None,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_consistency(descriptor)


@pytest.mark.parametrize("resnet_dt", [False, True])
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(resnet_dt: bool, prec: str) -> None:
    descriptor = DescrptSeAttenV2(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision=prec,
        resnet_dt=resnet_dt,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_export(descriptor, prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_compressed_forward(prec: str) -> None:
    descriptor = DescrptSeAttenV2(
        RCUT, RCUT_SMTH, [NSEL], NTYPES, precision=prec, attn_layer=0, seed=GLOBAL_SEED
    ).to(env.DEVICE)
    check_attention_compression(descriptor, prec)


def test_make_fx() -> None:
    descriptor = DescrptSeAttenV2(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    set_statistics(descriptor)
    check_gradients(descriptor)


@pytest.mark.parametrize("shared_level", [0, 1])
def test_share_params(shared_level: int) -> None:
    first = DescrptSeAttenV2(
        RCUT, RCUT_SMTH, [NSEL], NTYPES, attn_layer=2, seed=GLOBAL_SEED
    ).to(env.DEVICE)
    second = DescrptSeAttenV2(
        RCUT, RCUT_SMTH, [NSEL], NTYPES, attn_layer=2, seed=GLOBAL_SEED + 1
    ).to(env.DEVICE)
    set_statistics(first)
    second.share_params(first, shared_level=shared_level)
    assert first.type_embedding is second.type_embedding
    assert (first.se_atten is second.se_atten) == (shared_level == 0)
    with pytest.raises(NotImplementedError):
        second.share_params(first, shared_level=2)
