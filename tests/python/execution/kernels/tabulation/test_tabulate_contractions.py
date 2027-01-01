# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch
from numpy.polynomial import (
    Polynomial,
)

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se.angles import (
    AngularPairs,
)
from deepmd.dpmodel.descriptor.se.moments import (
    project_edges,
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
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.execution.kernels.matching.operations import (
    choose,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.execution.kernels.tabulation.derivatives import (
    check_derivatives,
)

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.native_ci,
    pytest.mark.skipif(
        not has_op("tabulate_points", default_device()),
        reason="Requires native point tabulation",
    ),
]


def _check(actual: torch.Tensor, expected: torch.Tensor, *inputs: torch.Tensor) -> None:
    dy = torch.linspace(
        -0.75, 1, expected.numel(), device=default_device(), dtype=expected.dtype
    ).reshape_as(expected)
    directions = tuple(torch.cos(v.detach()) for v in inputs)
    check_derivatives(actual, expected, inputs, dy, directions)


def _embedding(x: torch.Tensor, angular: bool) -> torch.Tensor:
    """Evaluate a quintic with linear continuations at both endpoints."""
    end = x.detach().clamp(-2 if angular else 0, 2)
    value = (1 + end / 4) ** 5
    slope = 1.25 * (1 + end / 4) ** 4
    return (value + slope * (x - end))[..., None] * x.new_tensor([0.25, -0.5, 1.0])


def _descriptor(cls: type, width: int, angular: bool, gated: bool) -> torch.nn.Module:
    """Load one species with a prescribed spline and type-pair gates."""
    options = {}
    if cls in (DescrptSeA, DescrptDPA1):
        options["axis_neuron"] = 2
    if gated:
        options.update(tebd_input_mode="strip", concat_output_tebd=False)
    if cls is DescrptDPA1:
        options["attn_layer"] = 0
    model = cls(
        3.0, 2.0, [width], ntypes=1, neuron=[3], precision="float64", seed=42, **options
    )

    # Expand the polynomial at the left endpoint of each unit interval.
    start = -2 if angular else 0
    rows = [(Polynomial([1 + k / 4, 0.25]) ** 5).coef for k in range(start, 2)]
    coefficients = np.array(rows)[:, None, :] * np.array([0.25, -0.5, 1.0])[:, None]
    grid = np.array([-1 if angular else 0, 1, 2, 1, 1], dtype=np.float64)
    tables = {
        "compress_data": [coefficients.reshape(len(rows), -1)],
        "compress_info": [grid],
    }
    if gated:
        tables["type_embd_data"] = np.arange(12).reshape(4, 3) / 8 - 0.75
    record = model.serialize()
    record["compress"] = {"@variables": tables}
    if cls is DescrptDPA1:
        record["compress"]["geo_compress"] = True
    return cls.deserialize(record).to(default_device())


@pytest.mark.parametrize(
    "cls", [DescrptSeA, DescrptSeR, DescrptSeT, DescrptSeTTebd, DescrptDPA1]
)
def test_tabulated_contraction(cls: type) -> None:
    """Check the full contractions, coordinate gradients and cotangent derivatives."""
    angular = cls in (DescrptSeT, DescrptSeTTebd)
    gated = cls in (DescrptDPA1, DescrptSeTTebd)
    width = 7
    model = _descriptor(cls, width, angular, gated)
    evaluate = choose(model, model)
    mean, _ = model.get_stat_mean_and_stddev()
    mean.fill_(0.125)
    xyz = torch.tensor(
        [[[0, 0, 0], [0.375, 0, 0], [-0.5, 0.25, 0.125], [5, 0, 0]]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    types = torch.zeros((1, 4), dtype=torch.long, device=default_device())
    graph = build_bounded_graph(xyz, types, None, 3.0, width, edge_dtype=xyz.dtype)
    inputs = [xyz]
    if gated:
        inputs.append(model.type_embd_data.requires_grad_())
    with patch.object(
        torch.ops.deepmd, "tabulate_points", wraps=torch.ops.deepmd.tabulate_points
    ) as lookup:
        result = evaluate(graph, types[0])
        assert lookup.called

    # The triangle contributes two neighbors at each vertex. The fourth
    # center has none. Vacancies retain their normalized zero geometry.
    pairs = types.new_tensor([[1, 2], [0, 2], [0, 1]])
    delta = xyz[0, pairs] - xyz[0, :3, None]
    inv = delta.norm(dim=-1, keepdim=True).reciprocal()
    raw = torch.cat((inv, delta * inv.square()), dim=-1)
    env = torch.nn.functional.pad(raw, (0, 0, 0, width - 2, 0, 1)) - 0.125
    if angular:
        direction = env[..., 1:]
        x = direction @ direction.mT
    else:
        x = env[..., 0]
    values = _embedding(x, angular)
    if gated:
        occupied = torch.nn.functional.pad(
            torch.ones_like(inv[..., 0]), (0, width - 2, 0, 1)
        )
        valid = occupied[:, :, None] * occupied[:, None, :] if angular else occupied
        values = values * (1 + valid[..., None] * model.type_embd_data[0])
    actual = result.invariant
    if angular:
        expected = (values * x[..., None]).mean((1, 2))
    elif cls is DescrptSeR:
        expected = values.mean(1) / 5
    else:
        moments = values.mT @ env / width
        expected = (moments @ moments[:, :2].mT).flatten(1)
        expected = torch.cat((expected, moments[..., 1:].flatten(1)), dim=1)
        actual = torch.cat((actual, result.rot_mat.flatten(1)), dim=1)

    _check(actual, expected, *inputs)


@pytest.mark.parametrize(
    ("dtype", "width"), [(torch.float32, 512), (torch.float64, 256)]
)
def test_wide_moments(dtype: torch.dtype, width: int) -> None:
    """Twenty-five basis components cross a projection block with a partial tail."""
    # 167 edges exceed the blocked-projection threshold at both widths.
    # The last center is empty. A purely radial row is followed by real edges.
    n = 167
    x = torch.linspace(
        0.1, 0.9, n, dtype=dtype, device=default_device()
    ).requires_grad_()
    scale = torch.linspace(-0.5, 0.25, width, dtype=dtype, device=default_device())
    grid = torch.tensor([0, 1, 1, 1, 1], dtype=dtype, device="cpu")
    table = scale[:, None] * scale.new_tensor([0, 0, 1, 0, 0, 0])
    embedding = torch.ops.deepmd.tabulate_points(table.reshape(1, -1), grid, x, False)
    basis = torch.sin(x.detach()[:, None] * x.new_tensor(range(1, 26)))
    basis[0, 1:] = 0
    basis.requires_grad_()
    dst = torch.arange(n, device=default_device()) // 84
    count = dst.new_tensor([84, n - 84, 0])
    actual = project_edges(dst, count, basis, embedding)
    reference = x.square()[:, None] * scale
    terms = basis[:, :, None] * reference[:, None, :]
    expected = torch.stack([part.sum(0) for part in terms.split([84, n - 84, 0])])
    _check(actual, expected, x, basis)


def test_angular_prefactor_and_empty_pairs() -> None:
    """Differentiate independent angular prefactors and spline arguments."""
    grid = torch.tensor([0, 1, 1, 1, 1], dtype=torch.float64, device="cpu")
    coefficients = torch.tensor(
        [[1, -2, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0], [1, 2, 1, 0, 0, 0]],
        dtype=torch.float64,
        device=default_device(),
    )
    for ni in (2, 0):
        count = 2 * ni * 3
        dot = torch.linspace(
            -1, 1, count, device=default_device(), dtype=coefficients.dtype
        )
        points = (0.8 * dot).requires_grad_()
        dot.requires_grad_()
        indices = torch.arange(count, device=default_device())
        pairs = AngularPairs(
            indices // 3, indices % 3, indices // 6, dot[:, None], None
        )
        embedding = torch.ops.deepmd.tabulate_points(coefficients, grid, points, True)
        expected = (dot * points.square()).reshape(2, ni, 3).sum((1, 2))
        _check(pairs.reduce(embedding, 2), expected[:, None], points, dot)


def test_coefficient_address_overflow() -> None:
    """The full grid exceeds the kernel index range even with zero points."""
    grid = torch.tensor([0, 1e6, 2e6, 1, 1], dtype=torch.float64, device="cpu")
    table = torch.empty((0, 6000), device=default_device(), dtype=grid.dtype)
    with pytest.raises(RuntimeError, match="32-bit kernel addressing range"):
        torch.ops.deepmd.tabulate_points(table, grid, table.new_empty(0), False)
