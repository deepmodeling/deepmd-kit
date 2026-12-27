# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest

import numpy as np
from packaging.version import parse as parse_version

from deepmd.tf.env import (
    tf,
)
from deepmd.tf.infer import (
    calc_model_devi,
)
from deepmd.tf.infer.model_devi import (
    make_model_devi,
)

from .test_model_devi import (
    _ModelDeviTest,
)


@unittest.skipIf(
    parse_version(tf.__version__) < parse_version("1.15"),
    f"The current tf version {tf.__version__} is too low to run the new testing model.",
)
class TestMakeModelDeviMix(_ModelDeviTest):
    model_names = ("se_atten_no_atten_1", "se_atten_no_atten_2")

    def setUp(self) -> None:
        self._write_system()
        self.mixed_atype = np.vstack([self.atype, self.atype])
        self.mixed_atype[1, 0] = 1
        self.mixed_atype[1, -1] = 0
        self.coord = np.vstack([self.coord, self.coord])
        self.box = np.vstack([self.box, self.box])

        np.save(os.path.join(self.data_dir, "set.000/coord.npy"), self.coord)
        np.save(os.path.join(self.data_dir, "set.000/box.npy"), self.box)
        np.save(
            os.path.join(self.data_dir, "set.000/real_atom_types.npy"), self.mixed_atype
        )

        self.expect = np.array(
            [
                [
                    0,
                    1.83881698e-01,
                    1.70085937e-04,
                    6.76134909e-02,
                    2.60789586e-01,
                    8.95047307e-02,
                    1.88914900e-01,
                    2.194880e-01,
                ],
                [
                    self.freq,
                    2.01793650e-01,
                    2.15067866e-04,
                    7.92811595e-02,
                    3.80715927e-01,
                    1.88116279e-01,
                    2.76809413e-01,
                    2.045956e-01,
                ],
            ]
        )

    def test_calc_model_devi(self) -> None:
        model_devi = calc_model_devi(
            self.coord,
            None,
            self.atype,
            self.graphs,
            frequency=self.freq,
            fname=self.output,
        )
        self._check_frames(model_devi, self.expect[0], self.expect[0])

    def test_calc_model_devi_mixed(self) -> None:
        model_devi = calc_model_devi(
            self.coord,
            None,
            self.mixed_atype,
            self.graphs,
            frequency=self.freq,
            fname=self.output,
            mixed_type=True,
        )
        self._check_frames(model_devi, self.expect[0], self.expect[1])

    def test_make_model_devi_mixed(self) -> None:
        make_model_devi(
            models=self.graph_dirs,
            system=self.data_dir,
            set_prefix="set",
            output=self.output,
            frequency=self.freq,
        )
        x = np.loadtxt(self.output)
        np.testing.assert_allclose(x, self.expect, rtol=1e-6)
