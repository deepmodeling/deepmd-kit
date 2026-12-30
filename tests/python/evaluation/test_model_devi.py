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
    calc_model_devi_v,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.training.checkpoints import (
    _build_graph_dpa1_model_and_params,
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


def test_real_error_mixed_frames(tmp_path: Path) -> None:
    """Compare the output file with compact, individually evaluated systems."""
    model, params = _build_graph_dpa1_model_and_params()
    path = str(tmp_path / "model.pt")
    _save_pt_checkpoint(model, params, path)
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
        empty = calc_model_devi(coords[:, :0], None, types[:, :0], [dp])
        np.testing.assert_equal(empty[:, 0], [0, 1])
        assert np.isnan(empty[:, 1:]).all()
    expected[4:, 7] = expected[:2, 7]
    np.testing.assert_allclose(np.loadtxt(output), expected, rtol=1e-6)
