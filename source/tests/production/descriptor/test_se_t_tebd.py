# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)

from ...seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
    NTYPES,
    RCUT,
    RCUT_SMTH,
    SEL,
    check_compression,
    check_consistency,
    check_export,
    check_gradients,
    set_statistics,
)


def _descriptor(precision: str, seed: int = GLOBAL_SEED) -> DescrptSeTTebd:
    return DescrptSeTTebd(
        RCUT, RCUT_SMTH, SEL, NTYPES, precision=precision, resnet_dt=True, seed=seed
    ).to(env.DEVICE)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_consistency(prec: str) -> None:
    check_consistency(_descriptor(prec), prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(prec: str) -> None:
    check_export(_descriptor(prec), prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_compressed_forward(prec: str) -> None:
    descriptor = DescrptSeTTebd(
        RCUT,
        RCUT_SMTH,
        SEL,
        NTYPES,
        precision=prec,
        tebd_input_mode="strip",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_compression(descriptor, prec, atol=1e-5 if prec == "float32" else 1e-10)


def test_make_fx() -> None:
    descriptor = _descriptor("float64")
    set_statistics(descriptor)
    check_gradients(descriptor)


@pytest.mark.parametrize("shared_level", [0, 1])
def test_share_params(shared_level: int) -> None:
    first = _descriptor("float64")
    second = _descriptor("float64", GLOBAL_SEED + 1)
    set_statistics(first)
    second.share_params(first, shared_level=shared_level)
    assert first.type_embedding is second.type_embedding
    assert (first.se_ttebd is second.se_ttebd) == (shared_level == 0)
    with pytest.raises(NotImplementedError):
        second.share_params(first, shared_level=2)
