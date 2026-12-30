# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execution and compilation of live PyTorch models."""

import os

# PyTorch initializes C++ logging at import. Set the default before loading Torch
# so recoverable CUDA allocator retries do not emit warnings.
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
