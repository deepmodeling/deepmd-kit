# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordered spline coefficients and grid metadata in descriptor records."""

from typing import (
    Any,
)

from deepmd.tensors.array_api import (
    to_numpy_array,
)


def spline_variables(descriptor: Any) -> dict:
    """Return the coefficient and grid arrays in network order."""
    return {
        "compress_data": [to_numpy_array(d) for d in descriptor.compress_data],
        "compress_info": [to_numpy_array(i) for i in descriptor.compress_info],
    }


def load_splines(descriptor: Any, variables: dict) -> None:
    """Restore the tables in the descriptor's execution environment."""
    data = variables["compress_data"]
    info = variables["compress_info"]
    bind = getattr(descriptor, "_bind_splines", None)
    if bind is None:
        descriptor.compress_data = data
        descriptor.compress_info = info
    else:
        bind(data, info)
