# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual atoms of mixed_type systems do not count in model deviations."""

import tempfile
import unittest
from itertools import (
    product,
)
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np

from deepmd.infer.model_devi import (
    make_model_devi,
)


class LinearModel:
    """Force k * x on each real atom; energy and diagonal virial are its sum."""

    def __init__(self, path: str, **kwargs) -> None:
        self.k = float(path)

    def get_type_map(self) -> list[str]:
        return ["O"]

    def get_dim_fparam(self) -> int:
        return 0

    get_dim_aparam = get_dim_fparam

    def eval(self, coord, box, atype, **kwargs):
        force = np.zeros((*atype.shape, 3))
        force[..., 0] = self.k * coord[:, 0::3] * (atype >= 0)
        total = force[..., 0].sum(axis=1, keepdims=True)
        return total, force, total * np.eye(3).reshape(1, 9)


class TestModelDeviVirtualAtoms(unittest.TestCase):
    def test_padding_does_not_change_the_deviation(self) -> None:
        # frames with 3, 2 and 0 real atoms, padded to 4 atoms
        x = np.array([[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 0.0, 0.0], [0.0] * 4])
        types = np.array([[0, 0, 0, -1], [0, 0, -1, -1], [-1] * 4])
        coord = np.stack([x, 0 * x, 0 * x], axis=-1)
        total = x.sum(axis=1)
        # Models k=1 and k=3 deviate by x per atom. Labels of k=2 give the same
        # RMS error. max_v, min_v, avg_v, max_f, min_f, avg_f, devi_e:
        expected = [
            [2.0, 0.0, np.sqrt(3 * 2.0**2) / 3, 3.0, 1.0, 2.0, 2.0],
            [4.5, 0.0, np.sqrt(3 * 4.5**2) / 3, 5.0, 4.0, 4.5, 4.5],
            [0.0] * 7,
        ]
        # Relative to the mean model or the labels, k=2, each real atom deviates by 0.5
        expected_relative = np.array(expected)
        expected_relative[:2, 3:6] = 0.5
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "system"
            set_dir = root / "set.000"
            set_dir.mkdir(parents=True)
            np.savetxt(root / "type.raw", np.zeros(4), fmt="%d")
            (root / "type_map.raw").write_text("O\n")
            np.save(set_dir / "real_atom_types.npy", types)
            np.save(set_dir / "coord.npy", coord.reshape(3, -1))
            np.save(set_dir / "box.npy", np.tile(10.0 * np.eye(3).reshape(9), (3, 1)))
            np.save(set_dir / "energy.npy", 2 * total)
            np.save(set_dir / "force.npy", 2 * coord.reshape(3, -1))
            np.save(set_dir / "virial.npy", np.outer(2 * total, np.eye(3)))
            for real_error, relative in product((False, True), (None, 0.0)):
                with (
                    self.subTest(real_error=real_error, relative=relative),
                    mock.patch("deepmd.infer.model_devi.DeepPot", LinearModel),
                ):
                    devi = make_model_devi(
                        models=["1", "3"],
                        system=str(root),
                        output=str(Path(temporary) / "model_devi.out"),
                        frequency=1,
                        real_error=real_error,
                        atomic=True,
                        relative=relative,
                    )[0]
                    # --atomic keeps one column per atom, also for padding
                    if relative is None:
                        np.testing.assert_allclose(devi[:, 1:8], expected)
                        np.testing.assert_allclose(devi[:, 8:], x)
                    else:
                        np.testing.assert_allclose(devi[:, 1:8], expected_relative)
                        np.testing.assert_allclose(devi[:, 8:], 0.5 * (types >= 0))
