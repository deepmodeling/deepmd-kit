# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.infer.model_devi import (
    calc_model_devi_v,
)


class TestCalcModelDeviVRelative(unittest.TestCase):
    """The relative virial deviation of a frame must not depend on the batch."""

    def setUp(self) -> None:
        rng = np.random.default_rng(20261224)
        self.nmodels = 4
        self.relative = 1.0
        # nframes == 9 broadcasts against the 9 virial components
        self.virials = {
            nframes: rng.normal(size=(self.nmodels, nframes, 9))
            for nframes in (1, 3, 9)
        }

    def _check(self, with_real: bool) -> None:
        for nframes, vs in self.virials.items():
            real_v = 1.1 * vs[0] if with_real else None
            devi = np.array(calc_model_devi_v(vs, real_v, relative=self.relative))
            self.assertEqual(devi.shape, (3, nframes))
            for ii in range(nframes):
                single = np.array(
                    calc_model_devi_v(
                        vs[:, ii : ii + 1],
                        None if real_v is None else real_v[ii : ii + 1],
                        relative=self.relative,
                    )
                )
                np.testing.assert_allclose(devi[:, ii], single[:, 0])

    def test_multiple_frames(self) -> None:
        self._check(with_real=False)

    def test_multiple_frames_real_error(self) -> None:
        self._check(with_real=True)

    def test_reference(self) -> None:
        vs = self.virials[3]
        std = np.std(vs, axis=0)
        magnitude = np.sqrt(np.sum(np.mean(vs, axis=0) ** 2, axis=1))
        expected = std / (magnitude[:, None] + self.relative)
        max_devi, min_devi, avg_devi = calc_model_devi_v(vs, relative=self.relative)
        np.testing.assert_allclose(max_devi, expected.max(axis=1))
        np.testing.assert_allclose(min_devi, expected.min(axis=1))
        np.testing.assert_allclose(avg_devi, np.linalg.norm(expected, axis=1) / 3)
