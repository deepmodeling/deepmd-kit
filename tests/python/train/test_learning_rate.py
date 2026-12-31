# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check learning-rate schedules against hand-computed phase boundaries."""

import numpy as np
import pytest

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.train.update.learning_rate import (
    LearningRateCosine,
    LearningRateExp,
    LearningRateWSD,
    make_learning_rate_schedule,
)

from ..support.serialization import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_TORCH,
)


@pytest.mark.parametrize(
    ("options", "decay"),
    [
        (
            {"type": "exp", "decay_steps": 1000},
            {500_000: 1e-3 * 1e-5 ** (490 / 990)},
        ),
        (
            {"type": "cosine"},
            {500_000: 1e-8 + (1e-3 - 1e-8) * (1 + np.cos(np.pi * 490 / 990)) / 2},
        ),
        ({"type": "wsd"}, {900_000: 1e-3, 950_000: 2 / (1e3 + 1e8)}),
        (
            {"type": "wsd", "decay_type": "cosine"},
            {
                900_000: 1e-3,
                925_000: 1e-8 + (1e-3 - 1e-8) * (1 + np.sqrt(0.5)) / 2,
                950_000: (1e-3 + 1e-8) / 2,
            },
        ),
        (
            {"type": "wsd", "decay_type": "linear"},
            {900_000: 1e-3, 925_000: 0.75e-3 + 0.25e-8, 950_000: (1e-3 + 1e-8) / 2},
        ),
    ],
    ids=["exp", "cosine", "wsd-inverse", "wsd-cosine", "wsd-linear"],
)
def test_learning_rate(options: dict, decay: dict[int, float]) -> None:
    """Warmup lasts 10,000 steps and WSD decays only in the final 100,000."""
    params = dict(options, start_lr=1e-3, stop_lr=1e-8, warmup_steps=10_000)
    schedule = make_learning_rate_schedule(params, num_steps=1_000_000)
    values = {
        0: 0.0,
        5000: 0.5e-3,
        10_000: 1e-3,
        **decay,
        1_000_000: 1e-8,
        2_000_000: 1e-8,
    }
    steps = np.array(list(values))
    reference = np.array(list(values.values()))
    np.testing.assert_allclose(
        [schedule.value(int(i)) for i in steps], reference, rtol=1e-10
    )
    inputs = [steps]
    if INSTALLED_TORCH:
        from deepmd.execution.runtime.tensor import (
            to_torch_tensor,
        )

        inputs.append(to_torch_tensor(steps))
    if INSTALLED_ARRAY_API_STRICT:
        import array_api_strict

        inputs.append(array_api_strict.asarray(steps))
    for batch in inputs:
        rates = to_numpy_array(schedule.value(batch))
        assert rates.shape == steps.shape
        np.testing.assert_allclose(rates, reference, rtol=1e-10)


@pytest.mark.parametrize(
    ("options", "schedule_type", "midpoint"),
    [
        ({"decay_steps": 5000}, LearningRateExp, 1e-4),
        ({"type": "cosine"}, LearningRateCosine, (1e-3 + 1e-5) / 2),
        ({"type": "wsd"}, LearningRateWSD, 1e-3),
    ],
)
def test_without_warmup(options: dict, schedule_type: type, midpoint: float) -> None:
    """A missing schedule type selects exponential decay without altering the input."""
    params = dict(options, start_lr=np.float64(1e-3), stop_lr_ratio=np.float64(0.01))
    schedule = make_learning_rate_schedule(params, num_steps=10_000)
    assert params == {**options, "start_lr": 1e-3, "stop_lr_ratio": 0.01}
    assert isinstance(schedule, schedule_type)
    assert schedule.value(np.array([5000], dtype=np.float32)).dtype == np.float32
    np.testing.assert_allclose(
        schedule.value(np.array([0, 5000, 10_000, 20_000])),
        [1e-3, midpoint, 1e-5, 1e-5],
        rtol=1e-10,
    )


@pytest.mark.parametrize("decay_rate", [None, 0.9])
def test_exponential_decay_period(decay_rate: float | None) -> None:
    """Nine complete decay periods follow the warmup."""
    schedule = LearningRateExp(
        start_lr=1e-3,
        stop_lr=1e-5,
        num_steps=10_000,
        decay_rate=decay_rate,
        decay_steps=1000,
        warmup_ratio=0.1,
        warmup_start_factor=0.1,
    )
    first_decay = 0.01 ** (1 / 9) if decay_rate is None else decay_rate
    np.testing.assert_allclose(
        schedule.value(np.array([0, 500, 1000, 1999, 2000])),
        [0.1e-3, 0.55e-3, 1e-3, 1e-3, first_decay * 1e-3],
        rtol=1e-10,
    )


@pytest.mark.parametrize("ratio, steps", [(0.289, 28), (0.29, 29), (0.291, 29)])
def test_decimal_phase_boundaries(ratio: float, steps: int) -> None:
    schedule = LearningRateWSD(
        start_lr=1e-3,
        stop_lr=1e-5,
        num_steps=100,
        warmup_ratio=ratio,
        decay_phase_ratio=ratio,
    )
    assert schedule.warmup_steps == schedule.decay_phase_steps == steps
    assert schedule.value(steps - 1) < schedule.value(steps)
    assert schedule.value(100 - steps) > schedule.value(101 - steps)


def test_wsd_decay_is_limited_to_steps_after_warmup() -> None:
    schedule = LearningRateWSD(
        start_lr=1e-3,
        stop_lr=1e-5,
        num_steps=10,
        warmup_steps=9,
        decay_phase_ratio=0.2,
    )
    assert schedule.decay_phase_steps == 1
    assert schedule.stable_steps == 0
    np.testing.assert_allclose(
        schedule.value(np.array([9, 10])), [1e-3, 1e-5], rtol=1e-10
    )


def test_scalar_decay_at_extreme_scales() -> None:
    """Sub-float32 decrements accumulate over long training schedules."""
    schedule = LearningRateExp(1e-3, 10_000_000, stop_lr_ratio=0.9, decay_steps=1)
    expected = 1e-3 * 0.9 ** (9_999_999 / 10_000_000)
    assert schedule.value(9_999_999) == pytest.approx(expected, rel=1e-9)
    tiny = LearningRateExp(1e-11, 100, stop_lr=0.0)
    assert 0 <= tiny.value(99) <= tiny.start_lr


@pytest.mark.parametrize("start", [0.0, -1e-3, np.inf, np.nan])
def test_rejects_invalid_initial_rate(start: float) -> None:
    with pytest.raises(ValueError, match="start_lr"):
        LearningRateExp(start_lr=start, stop_lr=1e-5, num_steps=10_000)


@pytest.mark.parametrize(
    "options",
    [
        {"decay_phase_ratio": 0.0},
        {"decay_phase_ratio": 1.1},
        {"decay_type": "bad_mode"},
    ],
)
def test_rejects_invalid_decay(options: dict) -> None:
    with pytest.raises(ValueError, match="decay"):
        LearningRateWSD(start_lr=1e-3, stop_lr=1e-5, num_steps=10_000, **options)
