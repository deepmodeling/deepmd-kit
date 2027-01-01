# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration of nonuniform DPA4C angular channels."""

import numpy as np
import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)

from .support import (
    CONFIG,
)


@pytest.mark.cpu_ci
def test_quadrupole_scales_are_independent_of_vector_width() -> None:
    """The six axial neighbors cancel the quadrupole in every channel."""
    sample = {
        "coord": np.zeros((1, 1, 3)),
        "atype": np.zeros((1, 1), dtype=np.int64),
        "box": (2.5 * np.eye(3)).reshape(1, 9),
    }
    # Both models have identical radial weights and degree-two alignment.
    # The ten Gram scales must include even the channels absent at degree one.
    standard = DescrptDPA4C(**CONFIG)
    narrow = DescrptDPA4C(**CONFIG, degree_channels=[8, 2, 4])
    standard.compute_input_stats([sample])
    narrow.compute_input_stats([sample])
    torch.testing.assert_close(
        narrow.stddev[8 + 3 : 8 + 3 + 10],
        standard.stddev[8 + 10 : 8 + 10 + 10],
        rtol=1e-12,
        atol=0.0,
    )
