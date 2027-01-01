# SPDX-License-Identifier: LGPL-3.0-or-later
"""Precision names resolve to the dtype of the requested array namespace."""

import array_api_compat
import ml_dtypes
import numpy as np
import pytest

from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
    get_xp_precision,
    safe_cast_array,
)


def test_numpy_precision() -> None:
    xp = array_api_compat.array_namespace(np.zeros(3))
    for name, dtype in {
        "float16": xp.float16,
        "float32": xp.float32,
        "float64": xp.float64,
        "single": xp.float32,
        "double": xp.float64,
        "global": GLOBAL_NP_FLOAT_PRECISION,
        "default": GLOBAL_NP_FLOAT_PRECISION,
        "bfloat16": ml_dtypes.bfloat16,
    }.items():
        assert get_xp_precision(xp, name) == dtype
    with pytest.raises(ValueError):
        get_xp_precision(xp, "invalid_precision")


def test_torch_precision() -> None:
    """Safe casts use native Torch dtypes for both the source and destination."""
    torch = pytest.importorskip("torch")
    mask = torch.tensor([True, False])
    torch.testing.assert_close(
        safe_cast_array(mask, "bool", "float32"),
        torch.tensor([1.0, 0.0], dtype=torch.float32),
    )

    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    xp = array_api_compat.array_namespace(values)
    dtype = get_xp_precision(xp, "bfloat16")
    assert dtype is torch.bfloat16
    cast = safe_cast_array(values, "float32", "bfloat16")
    native = xp.astype(values, dtype)
    assert cast.dtype == native.dtype == torch.bfloat16
    torch.testing.assert_close(cast, native)
    torch.testing.assert_close(xp.astype(cast, xp.float32), values)
