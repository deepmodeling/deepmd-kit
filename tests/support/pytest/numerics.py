# SPDX-License-Identifier: LGPL-3.0-or-later
"""Control reduction order and numerical precision."""

from collections.abc import (
    Iterator,
)

import pytest


@pytest.fixture
def deterministic_reductions(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fix the reference reduction order for numerical comparisons."""
    import torch

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


@pytest.fixture
def tf32_disabled() -> Iterator[None]:
    """Use IEEE float32 for cuBLAS and cuDNN and restore both backend flags."""
    import torch

    # The flags are dynamic attributes, not entries in the modules' dictionaries.
    backends = (torch.backends.cuda.matmul, torch.backends.cudnn)
    previous = [backend.allow_tf32 for backend in backends]
    try:
        for backend in backends:
            backend.allow_tf32 = False
        yield
    finally:
        for backend, allow_tf32 in zip(backends, previous, strict=True):
            backend.allow_tf32 = allow_tf32
