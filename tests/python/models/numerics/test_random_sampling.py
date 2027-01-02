# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import ml_dtypes
import numpy as np
import torch

from deepmd.tensors.array_api import (
    xp_uniform,
)
from deepmd.tensors.device import (
    default_device,
)


class TestXpUniform(unittest.TestCase):
    """Each backend draws with its own generator, on the reference device."""

    def test_torch_seed_replay(self) -> None:
        like = torch.zeros(7, dtype=torch.float64, device=default_device())
        with torch.random.fork_rng():
            torch.manual_seed(4321)
            a = xp_uniform(like, 512, 0.0, 2.0 * np.pi)
            torch.manual_seed(4321)
            b = xp_uniform(like, 512, 0.0, 2.0 * np.pi)
            torch.manual_seed(1234)
            c = xp_uniform(like, 512, 0.0, 2.0 * np.pi)

        assert a.shape == (512,)
        assert a.dtype == like.dtype
        assert a.device.type == like.device.type
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
        assert not torch.allclose(a, c)
        assert float(a.min()) >= 0.0
        assert float(a.max()) < 2.0 * np.pi

    def test_reference_stream(self) -> None:
        from deepmd.dpmodel.composition.evaluation.computation import (
            sample_mat,
        )
        from deepmd.train.sampling.plan import rng as sampling_rng

        like = np.empty(0, dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "rng"):
            xp_uniform(like, 3)

        rng = np.random.default_rng(777)
        expected = np.random.default_rng(777)
        for seed in (42, 43):
            with sampling_rng.use(np.random.RandomState(seed)):
                state = sampling_rng.get_state()
                draws = sample_mat((True, False, True), like, 3, rng=rng)
                np.testing.assert_array_equal(draws[0], expected.random(3))
                assert draws[1] is None
                np.testing.assert_array_equal(draws[2], expected.random(3))
                assert sampling_rng.get_state() == state

    def test_rounding_preserves_the_upper_bound(self) -> None:
        from unittest.mock import (
            Mock,
        )

        cases = ((ml_dtypes.bfloat16, 10), (np.float16, 13), (np.float32, 26))
        for dtype, shift in cases:
            with self.subTest(dtype=dtype):
                raw = np.array([0.0, 0.5, 1.0 - 2.0**-shift])
                assert dtype(raw[-1]) == 1.0
                rng = Mock(spec=np.random.Generator)
                rng.random.return_value = raw
                samples = xp_uniform(np.empty(0, dtype=dtype), 3, rng=rng)
                rng.random.assert_called_once_with(3)
                last = np.nextafter(dtype(1), dtype(0))
                assert samples.dtype == dtype
                np.testing.assert_array_equal(
                    samples, np.array([0, 0.5, last], dtype=dtype)
                )
