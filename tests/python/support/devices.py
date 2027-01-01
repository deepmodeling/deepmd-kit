# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device parameters for cases that select their own execution target."""

import pytest

CPU = pytest.param("cpu", marks=pytest.mark.cpu_ci)
CUDA = pytest.param("cuda", marks=pytest.mark.cuda_ci)
DEVICES = (CPU, CUDA)
NATIVE_DEVICES = (pytest.param("cpu", marks=pytest.mark.native_cpu_ci), CUDA)
