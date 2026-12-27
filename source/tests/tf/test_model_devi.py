# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest

import numpy as np

from deepmd.tf.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.tf.infer import (
    DeepPotential,
    calc_model_devi,
)
from deepmd.tf.infer.model_devi import (
    make_model_devi,
)
from deepmd.tf.utils.convert import (
    convert_pbtxt_to_pb,
)

from .common import (
    del_data,
    gen_data,
    infer_path,
)


class _ModelDeviTest(unittest.TestCase):
    model_names: tuple[str, ...]
    data_dir = "system"
    output = os.path.join(data_dir, "model_devi.out")
    freq = 10

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.graph_dirs = []
        cls.graphs = []
        for name in cls.model_names:
            pb = os.path.join(folder.name, f"{name}.pb")
            convert_pbtxt_to_pb(str(infer_path / f"{name}.pbtxt"), pb)
            cls.graph_dirs.append(pb)
            graph = DeepPotential(pb)
            cls.addClassCleanup(graph.close)
            cls.graphs.append(graph)

    def _write_system(self, nframes: int = 1) -> None:
        gen_data(nframes=nframes)
        self.addCleanup(del_data)
        with open(os.path.join(self.data_dir, "type_map.raw"), "w") as f:
            f.write("O\nH")
        self.atype = np.loadtxt(os.path.join(self.data_dir, "type.raw"), dtype=np.int32)
        self.coord = np.load(os.path.join(self.data_dir, "set.000/coord.npy"))
        self.box = np.load(os.path.join(self.data_dir, "set.000/box.npy"))

    def _check_frames(
        self, actual: np.ndarray, first: np.ndarray, second: np.ndarray
    ) -> None:
        np.testing.assert_array_equal(actual[:, 0], [0, self.freq])
        expected = np.stack([first[1:], second[1:]])
        np.testing.assert_allclose(actual[:, 1:], expected, rtol=1e-6)
        np.testing.assert_allclose(np.loadtxt(self.output), actual, rtol=1e-6)


class TestMakeModelDevi(_ModelDeviTest):
    model_names = ("deeppot", "deeppot-1")
    expect = np.array(
        [
            0,
            1.670048e-01,
            4.182279e-04,
            8.048649e-02,
            5.095047e-01,
            4.584241e-01,
            4.819783e-01,
            1.594131e-02,
        ]
    )

    def test_calc_model_devi(self) -> None:
        self._write_system()
        model_devi = calc_model_devi(
            np.vstack([self.coord, self.coord]),
            None,
            self.atype,
            self.graphs,
            frequency=self.freq,
            fname=self.output,
        )
        self._check_frames(model_devi, self.expect, self.expect)

    def test_make_model_devi(self) -> None:
        self._write_system()
        make_model_devi(
            models=self.graph_dirs,
            system=self.data_dir,
            set_prefix="set",
            output=self.output,
            frequency=self.freq,
        )
        x = np.loadtxt(self.output)
        np.testing.assert_allclose(x, self.expect, rtol=1e-6)

    def test_make_model_devi_real_error(self) -> None:
        self._write_system()
        np.save(os.path.join(self.data_dir, "set.000/virial.npy"), np.zeros((1, 9)))
        make_model_devi(
            models=self.graph_dirs,
            system=self.data_dir,
            set_prefix="set",
            output=self.output,
            frequency=self.freq,
            real_error=True,
        )
        x = np.loadtxt(self.output)
        np.testing.assert_allclose(
            x,
            np.array(
                [
                    0.000000e00,
                    6.709021e-01,
                    1.634359e-03,
                    3.219720e-01,
                    2.018684e00,
                    1.829748e00,
                    1.956474e00,
                    1.550898e02,
                ]
            ),
            rtol=1e-6,
        )

    def test_make_model_devi_atomic_relative(self) -> None:
        self._write_system(nframes=2)
        coord = self.coord.astype(GLOBAL_NP_FLOAT_PRECISION)
        box = self.box.astype(GLOBAL_NP_FLOAT_PRECISION)
        e1, f1, v1 = self.graphs[0].eval(coord, box, self.atype)
        e2, f2, v2 = self.graphs[1].eval(coord, box, self.atype)

        # The population standard deviation of two values is half their distance.
        natoms = self.atype.size
        energy = np.abs(e1 - e2) / (2 * natoms)
        force = np.linalg.norm(f1 - f2, axis=-1) / 2
        virial = np.abs(v1 - v2) / (2 * natoms)
        norm_f = np.linalg.norm((f1 + f2) / 2, axis=-1)
        norm_v = np.linalg.norm((v1 + v2) / (2 * natoms), axis=1, keepdims=True)
        for option, dev_f, dev_v in (
            ("relative", force / (norm_f + 1.0), virial),
            ("relative_v", force, virial / (norm_v + 1.0)),
        ):
            with self.subTest(option=option):
                output = os.path.join(self.data_dir, f"{option}.out")
                make_model_devi(
                    models=self.graph_dirs,
                    system=self.data_dir,
                    output=output,
                    frequency=self.freq,
                    atomic=True,
                    **{option: 1.0},
                )
                expected = np.column_stack(
                    (
                        np.arange(len(coord)) * self.freq,
                        dev_v.max(axis=1),
                        dev_v.min(axis=1),
                        np.sqrt(np.mean(dev_v**2, axis=1)),
                        dev_f.max(axis=1),
                        dev_f.min(axis=1),
                        dev_f.mean(axis=1),
                        energy,
                        dev_f,
                    )
                )
                np.testing.assert_allclose(np.loadtxt(output), expected, rtol=1e-6)


class TestMakeModelDeviFparamAparam(_ModelDeviTest):
    """Ensure dp model_devi accepts fparam and aparam."""

    model_names = ("fparam_aparam",)

    def setUp(self) -> None:
        gen_data(dim_fparam=1)
        self.addCleanup(del_data)
        coord = np.load(os.path.join(self.data_dir, "set.000/coord.npy"))
        box = np.load(os.path.join(self.data_dir, "set.000/box.npy"))
        atype_ = np.loadtxt(os.path.join(self.data_dir, "type.raw"))
        self.atype = np.zeros_like(atype_)
        np.savetxt(os.path.join(self.data_dir, "type.raw"), self.atype)
        self.coord = np.vstack([coord, coord])
        self.box = np.vstack([box, box])
        self.expect = np.zeros(8)
        nframes = self.box.size // 9
        self.fparam = np.repeat([0.25852028], nframes).reshape((nframes, 1))
        self.aparam = np.repeat(self.fparam, self.atype.size).reshape(
            (nframes, self.atype.size, 1)
        )

    def test_calc_model_devi(self) -> None:
        model_devi = calc_model_devi(
            self.coord,
            None,
            self.atype,
            self.graphs,
            frequency=self.freq,
            fname=self.output,
            fparam=self.fparam,
            aparam=self.aparam,
        )
        self._check_frames(model_devi, self.expect, self.expect)

    def test_make_model_devi(self) -> None:
        make_model_devi(
            models=self.graph_dirs,
            system=self.data_dir,
            set_prefix="set",
            output=self.output,
            frequency=self.freq,
        )
        x = np.loadtxt(self.output)
        np.testing.assert_array_equal(x, self.expect)
