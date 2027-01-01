# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise registrations required by the installed operator build."""

import pytest
import torch


@pytest.mark.native_ci
def test_native_operator_registration() -> None:
    from deepmd.execution.runtime import native as _library

    assert _library.load() is not None
    matrix = "deepmd::neighbor_matrix_to_csr_out"
    for operator in ("deepmd::neighbor_search", matrix):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(operator, "CPU"), operator
    if torch.version.cuda:
        for operator in (matrix, "deepmd::dpa4c_graph_compress", "deepmd_train::nodes"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(operator, "CUDA"), (
                operator
            )
