# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-local model deviation and comparison with measured labels."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.evaluation.model_devi import (
    calc_model_devi,
    calc_model_devi_f,
    calc_model_devi_v,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.models.dpa4c import (
    water_model,
)
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
)


def test_relative_virial() -> None:
    """Compare batches with the nine-component norm of each individual frame."""
    values = np.arange(9 * 9, dtype=float).reshape(9, 9) / 10
    predictions = np.stack((values, 1.5 * values + 1))
    for truth in (None, 2 * values):
        expected = []
        for frame, pair in enumerate(predictions.transpose(1, 0, 2)):
            center = pair.mean(axis=0) if truth is None else truth[frame]
            rms = np.sqrt(np.mean((pair - center) ** 2, axis=0))
            relative = rms / (np.linalg.norm(center) + 0.5)
            expected.append(
                [relative.max(), relative.min(), np.sqrt(np.mean(relative**2))]
            )
        for count in (1, 2, 9):
            actual = calc_model_devi_v(
                predictions[:, :count],
                None if truth is None else truth[:count],
                relative=0.5,
            )
            np.testing.assert_allclose(np.column_stack(actual), expected[:count])


def test_force_spread_at_single_precision() -> None:
    """A repeated model has no spread and a pair differs by half its separation."""
    force = np.zeros((3, 1, 1, 3), dtype=np.float32)
    force[..., 0] = 1.7
    assert calc_model_devi_f(force)[0].item() == 0.0
    force[0, ..., 0] = 1
    force[1, ..., 0] = np.nextafter(np.float32(1), np.float32(2))
    expected = np.finfo(np.float32).eps / 2
    assert calc_model_devi_f(force[:2])[0].item() == expected
    for level in (-1, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="relative"):
            calc_model_devi_f(force, relative=level)


def test_real_error_mixed_frames(tmp_path: Path) -> None:
    """Compare the output file with compact, individually evaluated systems."""
    params = water_model(precision="float64")
    params["type_map"] = ["H", "O"]
    path = str(tmp_path / "model.pt")
    _save_pt_checkpoint(get_model(params), params, path)
    types = np.array([[0, 1, 1], [1, -1, 0]])
    coords = np.array(
        [
            [[0.1, 0, 0], [1, 0.1, 0], [0, 1, 0.1]],
            [[0.1, 0, 0], [0, 0, 0], [0, 1.2, 0.1]],
        ]
    )
    (tmp_path / "type_map.raw").write_text("H O")
    (tmp_path / "type.raw").write_text("0 0 0")
    (tmp_path / "nopbc").touch()
    sets = [tmp_path / f"set.{index:03d}" for index in range(3)]
    for directory in sets:
        directory.mkdir()
        np.save(directory / "real_atom_types.npy", types)
        np.save(directory / "coord.npy", coords.reshape(2, -1))
    output = str(tmp_path / "model_devi.out")
    options = [
        "model-devi",
        "-m",
        path,
        "-s",
        str(tmp_path),
        "-o",
        output,
        "-f",
        "7",
        "--real_error",
        "--atomic",
        "--relative",
        "0.5",
        "--relative_v",
        "0.5",
    ]
    with pytest.raises(ValueError, match="--real_error"):
        main(options)

    energies = np.array([[0.0], [4.0]])
    virials = np.arange(18, dtype=float).reshape(2, 9)
    forces = np.ones_like(coords)
    forces[1, 1] = [np.inf, np.nan, -np.inf]
    np.save(sets[0] / "energy.npy", energies)
    np.save(sets[0] / "virial.npy", virials)
    np.save(sets[0] / "force.npy", forces.reshape(2, -1))
    np.save(sets[2] / "energy.npy", energies)
    with np.errstate(invalid="raise", divide="raise"):
        main(options)

    expected = np.full((6, 11), np.nan)
    expected[:, 0] = np.arange(6) * 7
    with DeepPot(path) as dp:
        for index, row in enumerate(types):
            real = row >= 0
            n = real.sum()
            energy, force, virial = dp.eval(coords[index, real], None, row[real])
            v = np.abs(virial[0] - virials[index])
            v /= np.linalg.norm(virials[index]) + 0.5 * n
            expected[index, 1:4] = v.max(), v.min(), np.sqrt(np.mean(v**2))
            f = np.linalg.norm(force[0] - 1, axis=1) / (np.sqrt(3) + 0.5)
            expected[index, 4:7] = f.max(), f.min(), f.mean()
            expected[index, 7] = abs(energy[0, 0] - energies[index, 0]) / n
            expected[index, 8:] = 0
            expected[index, 8:][real] = f
        error = calc_model_devi(
            coords[0], None, types[0].tolist(), [dp], real_data={"energy": energies[:1]}
        )
        assert np.isnan(error[0, 1:7]).all()
        np.testing.assert_allclose(error[0, 7], expected[0, 7])
        params["fitting_net"]["seed"] = 2
        second = tmp_path / "second.pt"
        _save_pt_checkpoint(get_model(params), params, second)
        with DeepPot(second) as other:
            a, b = [m.eval(coords, None, types) for m in (dp, other)]
            counts = (types >= 0).sum(axis=1)
            for models, factor in (
                ([dp, other], 0.5),
                ([dp, other, dp], np.sqrt(2) / 3),
            ):
                spread = calc_model_devi(coords, None, types, models, atomic=True)
                np.testing.assert_allclose(
                    spread[:, 7], factor * np.abs(a[0] - b[0]).ravel() / counts
                )
                force_spread = factor * np.linalg.norm(a[1] - b[1], axis=2)
                np.testing.assert_allclose(
                    spread[:, 8:], np.where(types >= 0, force_spread, 0)
                )
        with pytest.raises(ValueError, match="force reference shape"):
            calc_model_devi(coords, None, types, [dp], real_data={"force": forces[:1]})
        empty = calc_model_devi(coords[:, :0], None, types[:, :0], [dp])
        np.testing.assert_equal(empty[:, 0], [0, 1])
        assert np.isnan(empty[:, 1:]).all()
    expected[4:, 7] = expected[:2, 7]
    assert Path(output).read_text().count("# step") == 1
    np.testing.assert_allclose(np.loadtxt(output), expected, rtol=1e-6)


def test_ensemble_conditions_and_reference_axes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flat force table retains its frame axis, including one-atom frames."""
    params = water_model(precision="float64")
    params["type_map"] = ["H", "O"]
    plain = tmp_path / "plain.pt"
    _save_pt_checkpoint(get_model(params), params, plain)
    params["fitting_net"].update(numb_fparam=1, default_fparam=[0.5])
    conditioned = tmp_path / "conditioned.pt"
    _save_pt_checkpoint(get_model(params), params, conditioned)
    coord = np.zeros((2, 1, 3))
    reference = {"force": np.array([[1.0, 0, 0], [2.0, 0, 0]])}
    monkeypatch.chdir(tmp_path)
    with DeepPot(plain.name) as first, DeepPot(conditioned) as second:
        monkeypatch.chdir(tmp_path.parent)
        alias = tmp_path / "output"
        alias.hardlink_to(plain)
        previous = plain.read_bytes()
        plain.unlink()
        plain.write_bytes(previous)
        for output in (plain, alias):
            with pytest.raises(ValueError, match="conflicts with input"):
                calc_model_devi(coord, None, [0], [first], fname=str(output))
        with pytest.raises(ValueError, match="frequency"):
            calc_model_devi(coord, None, [0], [first], frequency=0)
        assert alias.read_bytes() == plain.read_bytes() == previous
        result = calc_model_devi(
            coord, None, [0], [first], real_data=reference, atomic=True
        )
        expected = np.repeat([[1.0], [2.0]], 4, axis=1)
        np.testing.assert_allclose(result[:, [4, 5, 6, 8]], expected)
        for models in ([first, second], [second, first]):
            with pytest.raises(ValueError, match="condition"):
                calc_model_devi(coord, None, [0], models)
