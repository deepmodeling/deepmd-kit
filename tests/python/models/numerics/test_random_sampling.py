# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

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

    def test_numpy_fallback_replays_under_the_project_seed(self) -> None:
        """The fallback uses deepmd's seeded generator, not a fresh one."""
        from deepmd.train.sampling.plan import rng as sampling_rng

        like = np.zeros(3, dtype=np.float64)
        self.addCleanup(sampling_rng.set_state, sampling_rng.get_state())
        sampling_rng.seed(777)
        a = xp_uniform(like, 64, -1.0, 1.0)
        sampling_rng.seed(777)
        b = xp_uniform(like, 64, -1.0, 1.0)
        sampling_rng.seed(778)
        c = xp_uniform(like, 64, -1.0, 1.0)

        assert a.shape == (64,)
        assert a.dtype == like.dtype
        np.testing.assert_array_equal(a, b)
        assert not np.allclose(a, c)
        assert a.min() >= -1.0
        assert a.max() < 1.0

    def test_rounding_preserves_the_upper_bound(self) -> None:
        from unittest.mock import (
            patch,
        )

        from deepmd.train.sampling.plan import rng as sampling_rng

        for dtype, shift in ((np.float16, 13), (np.float32, 26)):
            with self.subTest(dtype=dtype):
                raw = np.array([0.0, 0.5, 1.0 - 2.0**-shift])
                assert dtype(raw[-1]) == 1.0
                with patch.object(sampling_rng, "random", return_value=raw) as draw:
                    samples = xp_uniform(np.empty(0, dtype=dtype), 3)
                draw.assert_called_once_with(3)
                last = np.nextafter(dtype(1), dtype(0))
                assert samples.dtype == dtype
                np.testing.assert_array_equal(
                    samples, np.array([0, 0.5, last], dtype=dtype)
                )
