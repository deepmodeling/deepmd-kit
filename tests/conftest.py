# SPDX-License-Identifier: LGPL-3.0-or-later
"""Control tracing targets, reduction order and numerical precision in model tests."""

from __future__ import (
    annotations,
)

import logging
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import pytest

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


_INTEGRATION = Path(__file__).parent / "integration"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Validate MPI ownership before pytest applies marker filters."""
    for item in items:
        mpi = item.get_closest_marker("mpi") is not None
        targeted = any(
            item.get_closest_marker(mark) for mark in ("mpi_cpu", "mpi_cuda")
        )
        in_suite = item.path.is_relative_to(_INTEGRATION / "mpi")
        # LAMMPS launches its own ranks inside each host test.
        if mpi and not targeted and item.path.is_relative_to(_INTEGRATION / "lammps"):
            continue
        if mpi != targeted or mpi != in_suite:
            raise pytest.UsageError(
                f"{item.nodeid}: MPI cases belong in tests/integration/mpi "
                "and require mpi plus mpi_cpu or mpi_cuda"
            )


@pytest.fixture
def isolated_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Restore package handlers, propagation and cached child log levels."""
    logger = logging.getLogger("deepmd")
    level = logger.level
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    try:
        yield
    finally:
        logger.setLevel(level)
        for handler in logger.handlers:
            handler.close()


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


@pytest.fixture
def nvidia_target(monkeypatch: pytest.MonkeyPatch) -> Iterator[torch.device]:
    """Trace host tensors under the NVIDIA export policy without launching kernels."""
    import torch

    from deepmd.device import (
        parameter_placement,
    )
    from deepmd.execution.runtime import (
        env,
    )

    host = torch.device("cpu")
    monkeypatch.setattr(env, "DEVICE", host)
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with parameter_placement(host):
        yield torch.device("cuda")


@pytest.fixture
def calibrated_so2_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the calibration GPU's compute-to-bandwidth ratio for SO(2) dispatch."""
    from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
        so2_conv,
    )

    monkeypatch.setattr(so2_conv, "_device_ridge_scale", lambda: 1.0)
