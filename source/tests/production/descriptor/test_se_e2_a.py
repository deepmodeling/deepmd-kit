# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.se_e2_a import (
    DescrptSeA,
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
    set_statistics,
)


@pytest.mark.parametrize("resnet_dt", [False, True])
@pytest.mark.parametrize("prec", ["float64", "float32"])
@pytest.mark.parametrize("exclude", [[], [(0, 1)], [(1, 1)]])
def test_consistency(
    resnet_dt: bool, prec: str, exclude: list[tuple[int, int]]
) -> None:
    descriptor = DescrptSeA(
        RCUT,
        RCUT_SMTH,
        SEL,
        precision=prec,
        resnet_dt=resnet_dt,
        exclude_types=exclude,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_consistency(descriptor, prec)
    descriptor.reinit_exclude(exclude)
    assert isinstance(descriptor.emask, PairExcludeMask)


@pytest.mark.parametrize("resnet_dt", [False, True])
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(resnet_dt: bool, prec: str) -> None:
    descriptor = DescrptSeA(
        RCUT, RCUT_SMTH, SEL, precision=prec, resnet_dt=resnet_dt, seed=GLOBAL_SEED
    ).to(env.DEVICE)
    check_export(descriptor, prec)


@pytest.mark.parametrize("prec", ["float64", "float32"])
@pytest.mark.parametrize("one_side", [True, False])
def test_compressed_forward(prec: str, one_side: bool) -> None:
    descriptor = DescrptSeA(
        RCUT, RCUT_SMTH, SEL, precision=prec, type_one_side=one_side, seed=GLOBAL_SEED
    ).to(env.DEVICE)
    tol = 1e-5 if prec == "float32" else 1e-10
    check_compression(descriptor, prec, atol=tol, rtol=tol)


def test_make_fx() -> None:
    descriptor = DescrptSeA(
        RCUT, RCUT_SMTH, SEL, precision="float64", seed=GLOBAL_SEED
    ).to(env.DEVICE)
    set_statistics(descriptor)
    check_gradients(descriptor)


def test_has_message_passing_across_ranks() -> None:
    """se_e2_a is a single-layer local descriptor: no message passing,
    no cross-rank exchange ever needed.
    """
    import copy

    from deepmd.dpmodel.model.model import (
        get_model,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "sel": [20, 20],
            "neuron": [2, 4],
            "axis_neuron": 2,
            "type_one_side": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [4, 4],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1,
        },
    }
    desc = get_model(copy.deepcopy(config)).atomic_model.descriptor
    assert desc.has_message_passing() is False
    assert desc.has_message_passing_across_ranks() is False
