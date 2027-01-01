# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise registrations required by the installed operator build."""

import pytest
import torch


@pytest.mark.native_ci
def test_native_operator_registration() -> None:
    from deepmd import (
        _library,
    )

    assert _library.load() is not None
    assert torch._C._dispatch_has_kernel_for_dispatch_key(
        "deepmd::neighbor_search", "CPU"
    )
    if torch.version.cuda:
        for operator in (
            "deepmd::nv_matrix_to_canonical_into",
            "deepmd::dpa4c_graph_compress",
            "deepmd_train::nodes",
        ):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(operator, "CUDA"), (
                operator
            )
