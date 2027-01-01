# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ensemble disagreement and errors against measured trajectory labels."""

from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.cli.main import (
    main,
)
from deepmd.metrics.deviation import (
    POTENTIAL_OUTPUTS,
    compare,
)
from deepmd.quantities import (
    ModelOutputs,
    ObservedValues,
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
)


def test_relative_virial() -> None:
    """A rotation changes the components but preserves the full tensor norm."""
    real = np.array([[True, False, True], [True, True, True], [False] * 3])
    virial = np.zeros((3, 3, 3))
    virial[0, 0, 0] = 2
    virial[1, :2, :2] = 1.5
    virial[2] = np.nan
    force = np.zeros((*real.shape, 3))
    force[~real] = np.nan
    predictions = [
        ModelOutputs(
            {"energy": np.array([6, 9, 0]), "force": force, "virial": scale * virial},
            POTENTIAL_OUTPUTS,
        )
        for scale in (3, 1)
    ]
    with np.errstate(invalid="raise", divide="raise"):
        absolute = compare(predictions, real)
        np.testing.assert_equal(absolute["devi_v"], [1, 1, np.nan])
        spread = compare(predictions, real, relative_v=0.5)
        np.testing.assert_allclose(spread["relative_devi_v"], [0.4, 0.4, np.nan])
        np.testing.assert_equal(spread.valid("relative_devi_v"), [True, True, False])
        reference = compare(
            predictions,
            real,
            reference={
                "virial": virial,
                "energy": ObservedValues(
                    np.array([0, np.nan, 0]),
                    frame_present=np.array([True, False, True]),
                ),
            },
            relative_v=0.5,
        )
    np.testing.assert_allclose(reference["relative_devi_v"][:2], np.sqrt(2) / 1.5)
    assert not reference.valid("max_devi_f").any()
    np.testing.assert_equal(reference["devi_e"], [3, np.nan, np.nan])
    for level in (-1, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="relative_v"):
            compare(predictions, real, relative_v=level)


def test_force_spread_at_single_precision() -> None:
    """A repeated member has zero spread and a pair differs by half its separation."""
    force = np.array([[[1.7, 0, 0]]], dtype=np.float32)
    real = np.array([[True]])
    fields = {"energy": np.zeros(1), "virial": np.zeros((1, 3, 3)), "force": force}
    member = ModelOutputs(fields, POTENTIAL_OUTPUTS)
    assert compare([member] * 3, real)["max_devi_f"].item() == 0.0
    force[0, 0, 0] = 1
    other = force.copy()
    other[0, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    pair = [member, ModelOutputs({**fields, "force": other}, POTENTIAL_OUTPUTS)]
    assert compare(pair, real)["max_devi_f"].item() == np.finfo(np.float32).eps / 2
    invalid = ModelOutputs(fields, POTENTIAL_OUTPUTS, {"force": ~real})
    with pytest.raises(ValueError, match=r"Member 2.*force"):
        compare([member, invalid], real)


def test_member_condition_units(tmp_path: Path) -> None:
    """A temperature and a thermal energy cannot share one input column."""
    sessions = []
    for unit in ("K", "eV"):
        member = Mock(spec=infer.Session)
        member.input_specs = {"fparam": QuantitySpec((1,), unit)}
        member.output_specs = POTENTIAL_OUTPUTS
        member.type_map = ("O",)
        member.prepare.return_value.frame_requirements = FrameRequirements(
            conditions=member.input_specs
        )
        sessions.append(member)
    frames = AtomicFrames(
        np.zeros((1, 1, 3)), [0], conditions={"fparam": np.array([[300.0]])}
    )
    with pytest.raises(ValueError, match=r"Member 2.*fparam"):
        infer.model_deviation(sessions, frames)
    with pytest.raises(ValueError, match=r"Member 2.*fparam"):
        infer.write_model_deviation(sessions, [tmp_path], tmp_path / "report")
    for member in sessions:
        member.predict.assert_not_called()


def test_real_error_mixed_frames(tmp_path: Path) -> None:
    """A missing set or a vacancy affects only the corresponding measurements."""
    model = Path(__file__).parents[2] / "cases/reference/pt_expt/hybrid.pt"
    types = np.array([[0, -1, 1], [1, 0, 1]])
    coords = np.array(
        [
            [[0.1, 0, 0], [0, 0, 0], [0, 1.2, 0.1]],
            [[0.1, 0, 0], [1, 0.1, 0], [0, 1, 0.1]],
        ]
    )
    (tmp_path / "type_map.raw").write_text("C N")
    (tmp_path / "type.raw").write_text("0 0 0")
    (tmp_path / "nopbc").touch()
    sets = [tmp_path / f"set.{index:03d}" for index in range(3)]
    for directory in sets:
        directory.mkdir()
        np.save(directory / "real_atom_types.npy", types)
        np.save(directory / "coord.npy", coords.reshape(2, -1))
    output = tmp_path / "model_devi.out"
    options = [
        "model-devi",
        "-m",
        str(model),
        "-s",
        str(tmp_path),
        "-o",
        str(output),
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
    assert not output.exists()

    energies = np.array([0.0, 4.0])
    virials = np.arange(18, dtype=float).reshape(2, 3, 3)
    forces = np.ones_like(coords)
    forces[0, 1] = [np.inf, np.nan, -np.inf]
    np.save(sets[0] / "energy.npy", energies)
    np.save(sets[0] / "virial.npy", virials)
    np.save(sets[0] / "force.npy", forces.reshape(2, -1))
    np.save(sets[2] / "energy.npy", energies)
    np.save(sets[2] / "frame_mask.npy", np.array([1, 0]))
    with np.errstate(invalid="raise", divide="raise"):
        main(options)

    expected = np.full((6, 9), np.nan)
    expected[:, 0] = np.arange(6) * 7
    with infer.open_session(model, device="cpu") as session:
        for index, row in enumerate(types):
            real = row >= 0
            n = real.sum()
            prediction = session.predict(
                AtomicFrames(coords[index, real], row[real]),
                outputs=tuple(POTENTIAL_OUTPUTS),
            )
            error = np.linalg.norm(prediction["virial"][0] - virials[index])
            expected[index, 1] = error / (np.linalg.norm(virials[index]) + 0.5 * n)
            f = np.linalg.norm(prediction["force"][0] - 1, axis=1) / (np.sqrt(3) + 0.5)
            expected[index, 2:5] = f.max(), f.min(), f.mean()
            expected[index, 5] = abs(prediction["energy"][0] - energies[index]) / n
            expected[index, 6:][real] = f
        expected[4, 5] = expected[0, 5]
        frames = AtomicFrames(coords, types)
        spread = infer.model_deviation([session, session], frames, atomic=True)
        np.testing.assert_equal(spread.valid("devi_f"), types >= 0)
        np.testing.assert_equal(spread["devi_f"][types >= 0], 0.0)
        with pytest.raises(ValueError, match="force reference shape"):
            infer.model_deviation([session], frames, reference={"force": forces[:1]})
        with pytest.raises(ValueError, match="frequency"):
            infer.write_model_deviation([session], [tmp_path], output, frequency=0)
        before = output.read_bytes()
        with pytest.raises(ValueError, match="Incompatible deviation header"):
            infer.write_model_deviation([session], [tmp_path], output)
        assert output.read_bytes() == before
    assert output.read_text().count("# step") == 1
    np.testing.assert_allclose(np.loadtxt(output), expected, rtol=1e-8)
