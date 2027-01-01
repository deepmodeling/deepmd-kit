# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ranked radial, angular and type-embedded smooth descriptors."""

import itertools

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.descriptors.invariants.descriptor_checks import (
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
    ).to(default_device())


@pytest.mark.parametrize("cls", _DESCRIPTORS)
@pytest.mark.parametrize(
    ("precision", "resnet_dt", "exclude"),
    [("float64", False, []), ("float64", True, [(0, 1)]), ("float32", True, [(1, 1)])],
)
def test_consistency(
    cls: type, precision: str, resnet_dt: bool, exclude: list[tuple[int, int]]
) -> None:
    """Verify slot statistics, vacant slots and pair masks on a ranked graph."""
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


@pytest.mark.parametrize(
    "cls",
    [DescrptSeA, DescrptSeR, DescrptSeT, DescrptSeTTebd, DescrptDPA1],
)
def test_excluded_overlap(cls: type) -> None:
    """A coincident excluded pair still occupies both selected slots."""
    model = cls(4.0, 2.0, [1, 1], ntypes=2, exclude_types=[[0, 1]], seed=8)
    types = torch.tensor([[0, 1]], device=default_device())
    slots = torch.tensor([[[-1, 1], [0, -1]]], device=default_device())
    coord = torch.zeros((1, 2, 3), dtype=torch.float64, device=default_device())
    overlap = model(coord, types, slots)[0]
    graph = build_neighbor_graph(coord, types, None, 4.0)
    features = model.call_graph(graph, types[0]).invariant
    assert torch.isfinite(features).all()
    coord[0, 1, 0] = 1.0
    torch.testing.assert_close(
        overlap, model(coord, types, slots)[0], rtol=1e-7, atol=0
    )


@pytest.mark.parametrize("cls", [DescrptSeT, DescrptSeTTebd])
def test_angular_half_precision_normalization(cls: type) -> None:
    """Sixty-four finite pair terms overflow float16 before averaging."""
    corners = list(itertools.product((-1.0, 1.0), repeat=3))
    coord = torch.tensor(
        [[(0.0, 0.0, 0.0), *corners]], device=default_device(), dtype=torch.float64
    ) * (2.5 / np.sqrt(3))
    types = torch.zeros((1, 9), dtype=torch.int64, device=default_device())
    slots = torch.arange(1, 9, device=default_device()).reshape(1, 1, 8)
    graph = build_neighbor_graph(coord, types, None, 6.0)
    options = {}
    if cls is DescrptSeTTebd:
        options.update(ntypes=1, tebd_input_mode="strip", concat_output_tebd=False)
    for precision in ("float64", "float16"):
        model = cls(6.0, 3.0, [8], neuron=[1], seed=42, precision=precision, **options)
        _, scales = model.get_stat_mean_and_stddev()
        scales[..., 1:] = 0.04
        direct = model(coord, types, slots)[0][0, 0]
        if precision == "float64":
            expected = direct
            assert expected.item() * 64 > float(np.finfo(np.float16).max)
        else:
            compact = model.call_graph(graph, types.ravel()).invariant[0]
            for result in (direct, compact):
                torch.testing.assert_close(
                    result.double(), expected.double(), rtol=1e-3, atol=0
                )


@pytest.mark.parametrize(
    "cls,width,mean,scale",
    [
        (DescrptSeA, 512, 0.36, 0.025),
        (DescrptSeR, 1024, 0.8, 0.01),
        (DescrptSeT, 4, 0.0, 0.012),
        (DescrptSeTTebd, 4, 0.0, 0.012),
    ],
)
def test_half_precision_moments(
    cls: type, width: int, mean: float, scale: float
) -> None:
    """Large slot sums and angular dot products yield finite features and forces."""
    angular = cls in (DescrptSeT, DescrptSeTTebd)
    options = {"axis_neuron": 1} if cls is DescrptSeA else {}
    if cls is DescrptSeTTebd:
        options.update(ntypes=1, tebd_input_mode="strip", concat_output_tebd=False)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.3 if angular else 1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    types = torch.zeros((1, 2), dtype=torch.long, device=default_device())
    slots = types.new_full((1, 1, width), -1)
    slots[0, 0, 0] = 1
    for precision in ("float64", "float16"):
        model = cls(
            6.0,
            4.0,
            [width],
            neuron=[4 if angular else 1],
            seed=8,
            precision=precision,
            **options,
        ).to(default_device())
        offsets, scales = model.get_stat_mean_and_stddev()
        offsets[..., 0] = mean
        if angular:
            scales[..., 1:] = scale
        else:
            scales[..., 0] = scale
        direct = model(coord, types, slots)[0][0, 0]
        graph = build_neighbor_graph(coord, types, None, 6.0)
        compact = model.call_graph(graph, types.flatten()).invariant[0]
        for value in (direct, compact):
            (gradient,) = torch.autograd.grad(value.sum(), coord)
            if precision == "float64":
                reference = value, gradient
            else:
                torch.testing.assert_close(
                    (value.double(), gradient), reference, rtol=5e-3, atol=1e-6
                )


def test_shared_parameters_keep_task_specific_exclusion_state() -> None:
    params = {"sel": [4], "rcut": 6.0, "rcut_smth": 0.5}
    first = DescrptSeA(**params, exclude_types=[[0, 0]], seed=1)
    second = DescrptSeA(**params, seed=2)
    assert first.state_dict()["emask.type_mask"].tolist() == [0, 1, 1, 1]
    second.load_state_dict(first.state_dict(), strict=True)
    assert second.emask.type_mask.tolist() == [0, 1, 1, 1]
    assert second.serialize()["exclude_types"] == [(0, 0)]
    second.share_params(first, shared_level=0, resume=True)
    second.reinit_exclude([])
    assert first.emask.type_mask.tolist() == [0, 1, 1, 1]
    assert second.emask.type_mask.tolist() == [1, 1, 1, 1]
