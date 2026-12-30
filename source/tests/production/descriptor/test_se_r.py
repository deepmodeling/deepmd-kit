# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest
import torch

from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.se_r import (
    DescrptSeR,
)

from ...seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
    RCUT,
    RCUT_SMTH,
    SEL,
    check_compression,
    check_consistency,
    check_export,
    check_gradients,
    sample_graph,
    set_statistics,
)


@pytest.mark.parametrize("resnet_dt", [False, True])
@pytest.mark.parametrize("prec", ["float64", "float32"])
@pytest.mark.parametrize("exclude", [[], [(0, 1)], [(1, 1)]])
def test_consistency(
    resnet_dt: bool, prec: str, exclude: list[tuple[int, int]]
) -> None:
    descriptor = DescrptSeR(
        RCUT,
        RCUT_SMTH,
        SEL,
        precision=prec,
        resnet_dt=resnet_dt,
        exclude_types=exclude,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_consistency(descriptor, prec)


@pytest.mark.parametrize("resnet_dt", [False, True])
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(resnet_dt: bool, prec: str) -> None:
    descriptor = DescrptSeR(
        RCUT, RCUT_SMTH, SEL, precision=prec, resnet_dt=resnet_dt, seed=GLOBAL_SEED
    ).to(env.DEVICE)
    check_export(descriptor, prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_compressed_forward(prec: str) -> None:
    descriptor = DescrptSeR(RCUT, RCUT_SMTH, SEL, precision=prec, seed=GLOBAL_SEED).to(
        env.DEVICE
    )
    check_compression(descriptor, prec, atol=1e-5 if prec == "float32" else 1e-10)


@pytest.mark.parametrize("compressed", [False, True])
def test_make_fx(compressed: bool) -> None:
    descriptor = DescrptSeR(
        RCUT, RCUT_SMTH, SEL, precision="float64", seed=GLOBAL_SEED
    ).to(env.DEVICE)
    if compressed:
        descriptor.enable_compression(0.5)
    else:
        set_statistics(descriptor)
    check_gradients(descriptor)


def test_share_params() -> None:
    first = DescrptSeR(RCUT, RCUT_SMTH, SEL, seed=GLOBAL_SEED).to(env.DEVICE)
    second = DescrptSeR(RCUT, RCUT_SMTH, SEL, seed=GLOBAL_SEED + 1).to(env.DEVICE)
    set_statistics(first)
    second.share_params(first, shared_level=0)
    for name, module in first.named_children():
        assert getattr(second, name) is module
    for name, buffer in first.named_buffers(recurse=False):
        assert getattr(second, name) is buffer

    graph, types = sample_graph(first, "float64")
    torch.testing.assert_close(
        first.call_graph(graph, types),
        second.call_graph(graph, types),
        atol=0.0,
        rtol=0.0,
    )
    with pytest.raises(NotImplementedError):
        second.share_params(first, shared_level=1)
