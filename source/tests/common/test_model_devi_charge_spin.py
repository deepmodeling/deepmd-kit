# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model deviation must use the electronic state of each frame."""

import copy
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest

from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.utils.serialization import (
    save_dp_model,
)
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


def _save_dpa3_dpmodel(
    path: Path,
    *,
    seed: int,
    add_chg_spin_ebd: bool,
    default_chg_spin: list[float] | None,
) -> Path:
    """Serialize a small NumPy (dpmodel) DPA3 energy model for testing."""
    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa3",
            "repflow": {
                "n_dim": 4,
                "e_dim": 3,
                "a_dim": 3,
                "nlayers": 1,
                "e_rcut": 6.0,
                "e_rcut_smth": 2.0,
                "e_sel": 10,
                "a_rcut": 4.0,
                "a_rcut_smth": 2.0,
                "a_sel": 8,
                "axis_neuron": 2,
                "update_angle": False,
            },
            "concat_output_tebd": True,
            "precision": "float64",
            "add_chg_spin_ebd": add_chg_spin_ebd,
            "default_chg_spin": default_chg_spin,
            "seed": seed,
        },
        "fitting_net": {"neuron": [4, 4], "seed": seed},
    }
    model = get_model(copy.deepcopy(config))
    save_dp_model(
        str(path),
        {"model": model.serialize(), "model_def_script": config},
    )
    return path


def test_dpmodel_ensemble_charge_spin_model_devi(tmp_path: Path) -> None:
    """NumPy dpmodel evaluators must advertise and consume charge_spin in model-devi."""
    plain_path = _save_dpa3_dpmodel(
        tmp_path / "plain.dp",
        seed=1,
        add_chg_spin_ebd=False,
        default_chg_spin=None,
    )
    cond_default_path = _save_dpa3_dpmodel(
        tmp_path / "cond_default.dp",
        seed=2,
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    cond_required_path = _save_dpa3_dpmodel(
        tmp_path / "cond_required.dp",
        seed=3,
        add_chg_spin_ebd=True,
        default_chg_spin=None,
    )

    plain_dp = DeepPot(str(plain_path))
    cond_default_dp = DeepPot(str(cond_default_path))
    cond_required_dp = DeepPot(str(cond_required_path))

    assert not plain_dp.has_chg_spin_ebd()
    assert not plain_dp.has_default_chg_spin()
    assert cond_default_dp.has_chg_spin_ebd()
    assert cond_default_dp.has_default_chg_spin()
    assert cond_default_dp.deep_eval.get_dim_chg_spin() == 2
    assert cond_required_dp.has_chg_spin_ebd()
    assert not cond_required_dp.has_default_chg_spin()

    coord = np.array(
        [
            [0.0, 0.0, 0.0, 0.96, 0.0, 0.0, 0.0, 0.96, 0.0],
            [0.0, 0.0, 0.0, 1.02, 0.0, 0.0, 0.0, 0.98, 0.0],
        ],
        dtype=np.float64,
    )
    box = np.tile(np.diag([10.0, 10.0, 10.0]).reshape(1, 9), (2, 1))
    atype = np.array([0, 1, 1], dtype=np.int32)
    explicit_cs = np.array([[1.0, 2.0], [-1.0, 2.0]], dtype=np.float64)

    # Direct reference: per-atom energy std between plain and conditioned model.
    e_plain = plain_dp.eval(coord, box, atype)[0] / len(atype)
    e_cond_explicit = cond_default_dp.eval(coord, box, atype, charge_spin=explicit_cs)[
        0
    ] / len(atype)
    e_cond_default = cond_default_dp.eval(coord, box, atype)[0] / len(atype)
    expected_explicit = np.std(np.stack([e_plain, e_cond_explicit], axis=0), axis=0)[
        :, 0
    ]
    expected_default = np.std(np.stack([e_plain, e_cond_default], axis=0), axis=0)[:, 0]
    assert not np.allclose(expected_explicit, expected_default)

    # Python API must forward charge_spin to the NumPy conditioned member,
    # including when auto-batching splits frames across separate calls.
    batched_cond_dp = DeepPot(str(cond_default_path), auto_batch_size=len(atype))
    np.testing.assert_allclose(
        batched_cond_dp.eval(coord, box, atype, charge_spin=explicit_cs.tolist())[0]
        / len(atype),
        e_cond_explicit,
    )
    e_cond_broadcast = batched_cond_dp.eval(coord, box, atype, charge_spin=[1.0, 2.0])[
        0
    ] / len(atype)
    np.testing.assert_allclose(e_cond_broadcast[0], e_cond_explicit[0])
    devi_py = calc_model_devi(
        coord,
        box,
        atype,
        [plain_dp, cond_default_dp],
        charge_spin=explicit_cs,
    )
    np.testing.assert_allclose(devi_py[:, -1], expected_explicit)

    # CLI path (make_model_devi): register charge_spin.npy on set.000 and fall
    # back to default_chg_spin on set.001 when all conditioned models have one.
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    (sys_dir / "type.raw").write_text("0\n1\n1\n")
    (sys_dir / "type_map.raw").write_text("O\nH\n")
    for name in ("set.000", "set.001"):
        set_dir = sys_dir / name
        set_dir.mkdir()
        np.save(set_dir / "coord.npy", coord)
        np.save(set_dir / "box.npy", box)
    np.save(sys_dir / "set.000" / "charge_spin.npy", explicit_cs)

    devi_cli = make_model_devi(
        models=[str(plain_path), str(cond_default_path)],
        system=str(sys_dir),
        output=str(tmp_path / "dpmodel_devi.out"),
        frequency=1,
    )[0]
    np.testing.assert_allclose(
        devi_cli[:, -1],
        np.concatenate([expected_explicit, expected_default]),
    )

    # When a NumPy conditioned member has no default, a set missing
    # charge_spin.npy must fail loudly instead of silently skipping the file.
    with pytest.raises(RuntimeError, match="charge_spin"):
        make_model_devi(
            models=[str(plain_path), str(cond_required_path)],
            system=str(sys_dir),
            output=str(tmp_path / "dpmodel_devi_req.out"),
            frequency=1,
        )
