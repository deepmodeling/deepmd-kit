# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-layout expansion preserves the index-defined feature map."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.activation import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4_nn.indexing import (
    build_m_major_l_index,
    expand_degree_axis,
    map_degree_idx,
)
from deepmd.dpmodel.descriptor.dpa4_nn.norm import (
    ReducedEquivariantRMSNorm,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    DynamicRadialDegreeMixer,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so3 import (
    SO3Linear,
)


@pytest.mark.parametrize(
    "lmax,mmax,axis,scalar",
    [
        (0, None, 0, False),
        (0, None, 1, True),
        (0, 0, -1, False),
        (1, None, -1, True),
        (3, None, 1, False),
        (3, None, 0, True),
        (3, 0, 1, False),
        (3, 1, 0, False),
        (3, 1, -1, True),
        (3, 3, 1, True),
        (3, 3, -1, False),
    ],
)
def test_degree_expansion_matches_index_map(
    lmax: int, mmax: int | None, axis: int, scalar: bool
) -> None:
    """All full and reduced layouts broadcast each degree to its own orders."""
    indices = (
        map_degree_idx(lmax) if mmax is None else build_m_major_l_index(lmax, mmax)
    )
    first = 0 if scalar else 1
    indices = indices[first:] - first
    shape = [2, 3, 4]
    shape[axis] = lmax + 1 - first
    values = np.random.default_rng(42).normal(size=shape)
    expected = np.take(values, indices, axis=axis)
    actual = expand_degree_axis(values, lmax, mmax, axis=axis, scalar=scalar)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "layer,key",
    [
        (GatedActivation(lmax=2, mmax=1, channels=2), "expand_index"),
        (
            ReducedEquivariantRMSNorm(
                lmax=2, mmax=1, channels=2, degree_index_m=build_m_major_l_index(2, 1)
            ),
            "degree_index_m",
        ),
        (
            SO3Linear(lmax=2, in_channels=2, out_channels=2, seed=3, trainable=True),
            "expand_index",
        ),
        (
            DynamicRadialDegreeMixer(
                lmax=2, mmax=1, channels=2, mode="degree", seed=3, trainable=True
            ),
            "kernel_dense_index",
        ),
    ],
)
def test_rejects_inconsistent_serialized_layout(
    layer: GatedActivation
    | SO3Linear
    | DynamicRadialDegreeMixer
    | ReducedEquivariantRMSNorm,
    key: str,
) -> None:
    """Stored structural indices must describe the configured coefficient order."""
    data = layer.serialize()
    data["@variables"][key] = data["@variables"][key][::-1]
    with pytest.raises(ValueError, match=rf"{key}.*degree layout"):
        type(layer).deserialize(data)
