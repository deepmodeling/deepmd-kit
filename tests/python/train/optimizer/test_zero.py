# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optimizer sharding and its single-process behavior."""

import pytest

from deepmd.train.optimizer.zero import (
    optimizer_sharding,
)


def test_optimizer_sharding() -> None:
    training = {"zero_stage": 1}
    assert optimizer_sharding(training, 2)
    assert not optimizer_sharding({}, 2)
    training["change_bias_after_training"] = True
    assert not optimizer_sharding(training, 1)
    with pytest.raises(ValueError, match="change_bias_after_training"):
        optimizer_sharding(training, 2)
    for stage in (2, 3):
        with pytest.raises(ValueError, match="zero_stage"):
            optimizer_sharding({"zero_stage": stage}, 1)
