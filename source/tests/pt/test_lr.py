# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.pt.utils.learning_rate import (
    LearningRateExp,
)


class TestLearningRate(unittest.TestCase):
    def test_exponential_decay_boundaries(self) -> None:
        """Check partial, complete and automatically adjusted decay intervals."""
        start_lr = 1e-3
        stop_lr = 3.51e-8
        for num_steps, decay_steps, period in (
            (1000, 400, 400),
            (1500, 500, 500),
            (500, 500, 6),
        ):
            rate = (stop_lr / start_lr) ** (period / num_steps)
            steps = (
                0,
                period - 1,
                period,
                period + 1,
                num_steps - 1,
                num_steps,
                num_steps + period,
            )
            expected = [start_lr * rate ** (step // period) for step in steps]

            # An explicit rate decouples the minimum from the decay curve.
            for minimum, override in ((stop_lr, None), (1e-10, rate), (1e-5, rate)):
                with self.subTest(num_steps=num_steps, minimum=minimum):
                    schedule = LearningRateExp(
                        start_lr=start_lr,
                        stop_lr=minimum,
                        decay_steps=decay_steps if override is None else period,
                        num_steps=num_steps,
                        decay_rate=override,
                    )
                    self.assertEqual(schedule.decay_steps, period)
                    np.testing.assert_allclose(
                        [schedule.value(step) for step in steps],
                        np.maximum(expected, minimum),
                        rtol=1e-5,
                    )


if __name__ == "__main__":
    unittest.main()
