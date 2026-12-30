# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ranked radial, angular and type-embedded smooth descriptors."""

import pytest
import torch

from deepmd.execution.descriptors import (
    DescrptSeA,
    DescrptSeR,
    DescrptSeT,
    DescrptSeTTebd,
)
from deepmd.execution.runtime import (
    env,
)

from .....cases.seed import (
    GLOBAL_SEED,
)
from ..descriptor_cases import (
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

_DESCRIPTORS = (
    pytest.param(DescrptSeA, id="se_e2_a"),
    pytest.param(DescrptSeR, id="se_r"),
    pytest.param(DescrptSeT, id="se_t"),
    pytest.param(DescrptSeTTebd, id="se_t_tebd"),
)


def _descriptor(cls: type, precision: str, **options: object) -> torch.nn.Module:
    if cls is DescrptSeTTebd:
        options["ntypes"] = NTYPES
    return cls(
        RCUT, RCUT_SMTH, SEL, precision=precision, seed=GLOBAL_SEED, **options
    ).to(env.DEVICE)


@pytest.mark.parametrize("cls", _DESCRIPTORS)
@pytest.mark.parametrize(
    ("precision", "resnet_dt", "exclude"),
    [("float64", False, []), ("float64", True, [(0, 1)]), ("float32", True, [(1, 1)])],
)
def test_consistency(
    cls: type, precision: str, resnet_dt: bool, exclude: list[tuple[int, int]]
) -> None:
    """Compare the same slot statistics, vacant slots and pair masks with NumPy."""
    descriptor = _descriptor(cls, precision, resnet_dt=resnet_dt, exclude_types=exclude)
    check_consistency(descriptor, precision)


@pytest.mark.parametrize("cls", _DESCRIPTORS)
@pytest.mark.parametrize(
    ("precision", "resnet_dt"), [("float64", False), ("float32", True)]
)
def test_exportable(cls: type, precision: str, resnet_dt: bool) -> None:
    """Inference retains the invariant and rotation outputs at the requested precision."""
    check_export(_descriptor(cls, precision, resnet_dt=resnet_dt), precision)


@pytest.mark.parametrize(
    ("cls", "options"),
    [
        (DescrptSeR, {}),
        (DescrptSeT, {}),
        (DescrptSeA, {"type_one_side": False}),
        (DescrptSeA, {"type_one_side": True}),
        (DescrptSeTTebd, {"tebd_input_mode": "strip"}),
    ],
)
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_compressed_forward(cls: type, options: dict, precision: str) -> None:
    descriptor = _descriptor(cls, precision, **options)
    atol = 1e-5 if precision == "float32" else 1e-10
    check_compression(
        descriptor, precision, atol=atol, rtol=atol if cls is DescrptSeA else 1e-7
    )


@pytest.mark.parametrize(
    ("cls", "compressed"),
    [
        (DescrptSeA, False),
        (DescrptSeR, False),
        (DescrptSeR, True),
        (DescrptSeT, False),
        (DescrptSeTTebd, False),
    ],
)
def test_gradient_export(cls: type, compressed: bool) -> None:
    descriptor = _descriptor(cls, "float64", resnet_dt=cls is DescrptSeTTebd)
    if compressed:
        descriptor.enable_compression(0.5)
    else:
        set_statistics(descriptor)
    check_gradients(descriptor)
