# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check learning rates at hand-computable warmup and decay steps."""

import numpy as np
import pytest

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.train.learning_rate import (
    BaseLR,
)

from .common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
)


@pytest.mark.parametrize(
    ("options", "step", "expected"),
    [
        ({"type": "exp", "decay_steps": 1000}, 500_000, 1e-3 * 1e-5 ** (490 / 990)),
        (
            {"type": "cosine"},
            500_000,
            1e-8 + (1e-3 - 1e-8) * (1 + np.cos(np.pi * 490 / 990)) / 2,
        ),
        ({"type": "wsd"}, 950_000, 2 / (1e3 + 1e8)),
        (
            {"type": "wsd", "decay_type": "cosine"},
            925_000,
            1e-8 + (1e-3 - 1e-8) * (1 + np.sqrt(0.5)) / 2,
        ),
        ({"type": "wsd", "decay_type": "linear"}, 925_000, 0.75e-3 + 0.25e-8),
    ],
)
def test_learning_rate(options: dict, step: int, expected: float) -> None:
    """The last 100,000 steps of WSD decay after a constant-rate plateau."""
    schedule = BaseLR(
        **options,
        start_lr=1e-3,
        stop_lr=1e-8,
        num_steps=1_000_000,
        warmup_steps=10_000,
    )
    steps = np.array([5000, step])
    reference = [0.5e-3, expected]
    np.testing.assert_allclose(schedule.value(steps), reference, atol=1e-10)
    if INSTALLED_PT_EXPT:
        from deepmd.pt_expt.runtime.tensor import (
            to_torch_tensor,
        )

        rates = schedule.value(to_torch_tensor(steps))
        np.testing.assert_allclose(to_numpy_array(rates), reference, atol=1e-10)
    if INSTALLED_ARRAY_API_STRICT:
        import array_api_strict

        rates = schedule.value(array_api_strict.asarray(steps))
        np.testing.assert_allclose(to_numpy_array(rates), reference, atol=1e-10)
