# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model deviation must use the electronic state of each frame."""

from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest

from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.infer.model_devi import (
    calc_model_devi,
    make_model_devi,
)


def _model(
    conditioned: bool, default: bool = True, *, has_spin: bool = False
) -> DeepPot:
    model = Mock(spec=DeepPot)
    model.get_type_map.return_value = ["H"]
    model.get_dim_fparam.return_value = model.get_dim_aparam.return_value = 0
    model.has_spin = has_spin
    model.has_chg_spin_ebd.return_value = conditioned
    model.has_default_chg_spin.return_value = default

    def evaluate(coord, box, atype, charge_spin=None, spin=None, **kwargs):
        nframes = len(coord)
        if conditioned:
            if charge_spin is None:
                assert default
                charge_spin = np.tile([[0.0, 3.0]], (nframes, 1))
            value = np.sum(charge_spin, axis=1, keepdims=True)
        else:
            assert charge_spin is None
            value = np.zeros((nframes, 1))
        if has_spin:
            assert spin is not None
            value += spin.reshape(nframes, -1)[:, :1]
        else:
            assert spin is None
        return value, np.zeros((nframes, 1, 3)), np.zeros((nframes, 9))

    model.eval.side_effect = evaluate
    return model


def test_calc_model_devi_charge_spin() -> None:
    result = calc_model_devi(
        np.zeros((2, 3)),
        None,
        np.array([0]),
        [_model(False), _model(True)],
        charge_spin=np.array([[0.0, 1.0], [1.0, 2.0]]),
    )
    # Standard deviation of two one-atom energies, 0 and charge + multiplicity.
    np.testing.assert_allclose(result[:, -1], [0.5, 1.5])


def test_make_model_devi_charge_spin(tmp_path: Path) -> None:
    (tmp_path / "nopbc").touch()
    (tmp_path / "type.raw").write_text("0\n")
    for name in ("set.000", "set.001"):
        directory = tmp_path / name
        directory.mkdir()
        np.save(directory / "coord.npy", np.zeros((2, 3)))
    np.save(tmp_path / "set.000" / "charge_spin.npy", [[0, 1], [1, 2]])

    def run(default: bool):
        models = [_model(False), _model(True, default)]
        with patch("deepmd.infer.model_devi.DeepPot", side_effect=models):
            return make_model_devi(
                models=["plain", "conditioned"],
                system=str(tmp_path),
                output=str(tmp_path / "devi.out"),
                frequency=1,
            )[0]

    np.testing.assert_allclose(run(True)[:, -1], [0.5, 1.5, 1.5, 1.5])
    with pytest.raises(RuntimeError, match="charge_spin"):
        run(False)


def test_atomic_spin_and_frame_condition(tmp_path: Path) -> None:
    """A model may need both per-atom vectors and a frame-level pair."""
    (tmp_path / "nopbc").touch()
    (tmp_path / "type.raw").write_text("0\n")
    directory = tmp_path / "set.000"
    directory.mkdir()
    np.save(directory / "coord.npy", np.zeros((2, 3)))
    np.save(directory / "charge_spin.npy", [[0, 1], [1, 2]])

    def run():
        models = [_model(False), _model(True, has_spin=True)]
        with patch("deepmd.infer.model_devi.DeepPot", side_effect=models):
            return make_model_devi(
                models=["plain", "spin"],
                system=str(tmp_path),
                output=str(tmp_path / "devi.out"),
                frequency=1,
            )[0]

    with pytest.raises(RuntimeError, match=r"spin\.npy"):
        run()
    np.save(directory / "spin.npy", [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    result = run()
    assert result.shape == (2, 8)
    np.testing.assert_allclose(result[:, -1], [0.5, 2.0])
