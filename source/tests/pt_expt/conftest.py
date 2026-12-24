# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conftest for pt_expt tests.

Safety net: pops any leaked ``torch.utils._device.DeviceContext`` modes
from the torch function mode stack before each test.

The primary leak source was ``source/tests/pt/__init__.py`` which calls
``torch.set_default_device("cuda:9999999")``; pt_expt tests previously
imported shared mixins from ``tests.pt.model``, triggering that init.
This was fixed by moving the shared mixins to ``tests.common.test_mixins``
so pt_expt tests no longer import from the ``tests.pt`` package.
"""

from collections.abc import (
    Iterator,
)

import pytest
import torch
import torch.utils._device as _device
from torch.overrides import (
    _get_current_function_mode_stack,
)

# ``deepmd.pt_expt.utils.comm`` is now lazy: libdeepmd_op_pt.so is only
# loaded when ``ensure_comm_registered()`` is explicitly called from the
# with_comm_dict export path.  Tests that don't exercise that path never
# load the op library, preserving fake-op registration order.


def _pop_device_contexts() -> list:
    """Pop all stale DeviceContext modes from the torch function mode stack."""
    popped = []
    while True:
        modes = _get_current_function_mode_stack()
        if not modes:
            break
        top = modes[-1]
        if isinstance(top, _device.DeviceContext):
            top.__exit__(None, None, None)
            popped.append(top)
        else:
            break
    return popped


@pytest.fixture(autouse=True, scope="session")
def _clear_leaked_device_context_session():
    """Pop any stale DeviceContext once at session start."""
    _pop_device_contexts()


@pytest.fixture(autouse=True)
def _clear_leaked_device_context():
    """Pop any stale ``DeviceContext`` before each test (safety net)."""
    _pop_device_contexts()


@pytest.fixture
def deterministic_reductions(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fix the reference reduction order for numerical comparisons."""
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
def calibrated_so2_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the calibration GPU's compute-to-bandwidth ratio for SO(2) dispatch."""
    from deepmd.pt_expt.kernels.cuda.dpa4 import (
        so2_conv,
    )

    monkeypatch.setattr(so2_conv, "_device_ridge_scale", lambda: 1.0)
