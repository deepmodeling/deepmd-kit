# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execution and compilation of live PyTorch models."""

import os

from .binding import (
    Request,
    Target,
    bind,
    build_entry,
)

__all__ = ["Request", "Target", "bind", "build_entry"]

# PyTorch reads the native logging threshold during initialization.
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")

_MPI_RANK_VARS = (
    "OMPI_COMM_WORLD_RANK",
    "PMIX_RANK",
    "PMI_RANK",
    "MV2_COMM_WORLD_RANK",
)
# Enable expandable CUDA allocator segments before PyTorch initializes to avoid
# caching-allocator fragmentation on variable-size batches and large systems.
# Preserve any explicit user policy under either spelling, and skip under MPI
# launchers where expandable segments conflict with Open MPI over UCX.
if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    and not any(var in os.environ for var in _MPI_RANK_VARS)
):
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
