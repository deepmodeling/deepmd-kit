# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-frame atom selection and normalization in dp test."""

from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.config.factory import (
    get_model,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
    serialize_model,
)
from deepmd.evaluation.compare import (
    evaluate_dataset,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
)
from deepmd.evaluation.energy import (
    EnergyTester,
)
from deepmd.infer import (
    DeepEval,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    merge_weighted_errors,
    weighted_average,
)
from deepmd.metrics.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
)

from ...cases.data.lmdb import (
    _array,
    write_lmdb,
)
from .predictions import (
    predict_columns,
)


def _save_readout(
    path: Path, fitting: dict, *, excluded: tuple[int, ...] = (1,)
) -> None:
    """Share the same two-element descriptor across distinct output contracts."""
    params = {
        "type_map": ["H", "O"],
        "atom_exclude_types": list(excluded),
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut": 3.0,
            "rcut_smth": 2.0,
            "neuron": [2, 4],
            "axis_neuron": 2,
            "seed": 1,
        },
        "fitting_net": {"neuron": [4], "seed": 12, **fitting},
    }
    save_dp_model(str(path), serialize_model(get_model(params)))


def test_property_with_tensor_name(tmp_path: Path) -> None:
    """A two-component property named dipole keeps its labels and frame sum."""
    path = tmp_path / "property.dp"
    _save_readout(path, {"type": "property", "property_name": "dipole", "task_dim": 2})
    folder = tmp_path / "set.000"
    folder.mkdir()
    (tmp_path / "type.raw").write_text("0 0 0")
    (tmp_path / "nopbc").touch()
    np.save(folder / "coord.npy", [[0.0, 0, 0, 0, 0, 0, 0, 1, 0]])
    np.save(folder / "real_atom_types.npy", [[0, -1, 0]])
    np.save(folder / "dipole.npy", [[1.0, 2.0]])
    np.save(folder / "atom_dipole.npy", [[1.0, 0, np.nan, np.nan, 0, 2.0]])
    prefix = str(tmp_path / "detail")
    main(["test", "-m", str(path), "-s", str(tmp_path), "-a", "-d", prefix])
    frame = np.loadtxt(prefix + ".property.out.0")
    atoms = np.loadtxt(prefix + ".aproperty.out.0")
    np.testing.assert_array_equal(frame[:, 0], [1, 2])
    np.testing.assert_array_equal(atoms[:, 0], [1, 0, 0, 2])
    assert np.isfinite(atoms[:, 1]).all() and np.any(atoms[:, 1])
    np.testing.assert_allclose(frame[:, 1], atoms[:, 1].reshape(2, 2).sum(axis=0))

    report = evaluate_dataset(path, tmp_path, atomic=True)
    assert (report.model, report.head, report.output_kind, report.readout) == (
        str(path),
        None,
        "property",
        "dipole",
    )
    assert [(s.source, s.frames) for s in report.sources] == [(str(tmp_path), 1)]
    assert report.sources[0].metrics.keys() == {
        "mae_property",
        "rmse_property",
        "mae_aproperty",
        "rmse_aproperty",
    }
    assert report.metrics.keys() == {"mae_property", "rmse_property"}
    assert report.sources[0].metrics["mae_aproperty"].weight == 4.0
    assert report.metrics["mae_property"].weight == 2.0
    assert all(m.unit is None for m in report.sources[0].metrics.values())


@pytest.mark.parametrize(
    "fitting,name,metric",
    [
        (
            {"type": "property", "property_name": "type", "task_dim": 2},
            "type",
            "aproperty",
        ),
        ({"type": "dos", "numb_dos": 2}, "dos", "ados"),
        ({"type": "ener"}, "energy", "ae"),
    ],
)
def test_atomic_contributions(
    tmp_path: Path, fitting: dict, name: str, metric: str
) -> None:
    """Frame labels retain their values and excluded centers contribute no errors."""
    path = tmp_path / "model.dp"
    _save_readout(path, fitting)
    coord = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    types = np.array([0, 1])
    with DeepEval(path) as model:
        outputs = model.predict(coord, None, types, atomic=True)
        target = outputs[name].ravel()
        # H contributes to the frame sum. The excluded O has no atomic label.
        atoms = outputs[f"atom_{name}"].reshape(2, -1).copy()
        atoms[0] += 2
        atoms[1] = np.nan
        key = "atom_ener" if name == "energy" else f"atom_{name}"
        folder = tmp_path / "set.000"
        folder.mkdir()
        (tmp_path / "type.raw").write_text("0 1")
        (tmp_path / "nopbc").touch()
        for field, value in (("coord", coord), (name, target), (key, atoms)):
            np.save(folder / f"{field}.npy", value.reshape(1, -1))
        record = {
            "coords": _array(coord),
            "atom_types": _array(types),
            name: _array(target),
            key: _array(atoms),
            "label:type": _array(np.array([8.0, 9.0])),
        }
        db = write_lmdb(
            tmp_path / "test.lmdb",
            {
                "nframes": 1,
                "frame_idx_fmt": "012d",
                "type_map": ["H", "O"],
                "system_info": {"natoms": [1, 1]},
            },
            [record],
        )
        for source in (tmp_path, db):
            prefix = tmp_path / "detail"
            report = evaluate_dataset(model, source, atomic=True, detail_file=prefix)
            errors = report.sources[0].metrics
            mae = errors[f"mae_{metric}"]
            assert (mae.value, mae.weight) == pytest.approx((2.0, target.size))
            if name == "dos":
                assert all(m.unit is None for m in errors.values())
            if name == "type":
                assert errors["mae_property"].value == pytest.approx(0.0, abs=1e-12)
                frame = np.loadtxt(f"{prefix}.property.out.0")
                np.testing.assert_allclose(frame[:, 0], target)
                atom = np.loadtxt(f"{prefix}.aproperty.out.0")
                np.testing.assert_allclose(atom[:, 0], atoms[0])


@pytest.mark.parametrize(
    "kind,label,width", [("dipole", "dipole", 3), ("polar", "polarizability", 9)]
)
def test_tensor_without_contributing_types(
    tmp_path: Path, kind: str, label: str, width: int
) -> None:
    """An empty atomic selection leaves a measured zero frame tensor valid."""
    path = tmp_path / f"{kind}.dp"
    _save_readout(path, {"type": kind}, excluded=(0, 1))
    folder = tmp_path / "set.000"
    folder.mkdir()
    (tmp_path / "type.raw").write_text("0 1")
    (tmp_path / "nopbc").touch()
    np.save(folder / "coord.npy", [[0.0, 0, 0, 1, 0, 0]])
    np.save(folder / f"atom_{label}.npy", np.ones((1, 2 * width)))
    np.save(folder / f"{label}.npy", np.zeros((1, width)))

    with DeepEval(path) as model:
        atoms = evaluate_dataset(model, tmp_path, atomic=True)
        frame = evaluate_dataset(model, tmp_path)
    assert not atoms.sources[0].metrics and not atoms.metrics
    metrics = frame.sources[0].metrics
    assert metrics.keys() == {"rmse"}
    assert (metrics["rmse"].value, metrics["rmse"].weight) == (0.0, width)


def test_mixed_dipole_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batched tensor test follows each frame's selected atoms in input order."""
    path = tmp_path / "dipole.dp"
    _save_readout(path, {"type": "dipole", "numb_aparam": 1})
    dp = DeepEval(str(path), auto_batch_size=False)
    types = np.array([[1, 1, -1], [0, 0, 1], [0, 1, 0], [1, 0, -1]])
    coord = np.tile([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.1, 0.3]], (4, 1, 1))
    aparam = np.arange(types.size).reshape(types.shape) / 10
    atoms = np.stack(
        [
            dp.eval(c, None, t, aparam=a)[0]
            for c, t, a in zip(coord, types, aparam, strict=True)
        ]
    )
    assert np.any(atoms)
    selected = types == 0
    frame = np.where(selected[..., None], atoms, 0).sum(axis=1)
    delta = np.arange(1.0, 5.0)[:, None]
    atomic_labels = np.where(selected[..., None], atoms + delta[..., None], np.nan)
    system = tmp_path / "data"
    folder = system / "set.000"
    folder.mkdir(parents=True)
    (system / "type.raw").write_text("0\n0\n0\n")
    (system / "nopbc").touch()
    np.save(folder / "coord.npy", coord)
    np.save(folder / "real_atom_types.npy", types)
    np.save(folder / "aparam.npy", aparam)
    np.save(folder / "atom_dipole.npy", atomic_labels)
    np.save(folder / "dipole.npy", frame + delta)

    for atomic in (False, True):
        counts = selected.sum(axis=1) if atomic else np.ones(len(types), dtype=int)
        expected_rmse = np.sqrt(np.average(delta[:, 0] ** 2, weights=counts))
        for budget in (3, 100):
            monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", str(budget))
            data = DeepmdData(
                str(system), type_map=dp.get_type_map(), shuffle_test=False
            )
            report = evaluate_dataset(
                dp, data, atomic=atomic, detail_file=tmp_path / "detail"
            )
            error = report.metrics["rmse"]
            np.testing.assert_allclose(
                (error.value, error.weight), (expected_rmse, 3 * counts.sum())
            )
            header, *rows = (tmp_path / "detail.out").read_text().splitlines()
            if atomic:
                assert "reference tensors, then predictions" in header
                assert "x, y, z" in header
            for i, row in zip(np.flatnonzero(counts), rows, strict=True):
                pred = atoms[i, selected[i]].ravel() if atomic else frame[i]
                np.testing.assert_allclose(
                    np.fromstring(row, sep=" "), np.r_[pred + delta[i], pred]
                )

    report = evaluate_dataset(dp, [system], atomic=False)
    assert (report.head, report.output_kind, report.readout) == (
        None,
        "dipole",
        "dipole",
    )
    assert report.sources[0].metrics.keys() == {"rmse", "rmse_sqrtn", "rmse_n"}
    assert report.metrics.keys() == {"rmse"}
    assert all(m.unit is None for m in report.sources[0].metrics.values())


def _evaluate(
    types: np.ndarray | list[list[int]],
    padding_error: float,
    *,
    detail_file: Path | None = None,
    split: bool = False,
    find_force: float = 1.0,
    zero_real_pref: bool = False,
    periodic: bool = False,
) -> tuple[dict, list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate padding cases together and per frame for reduction checks."""
    types = np.asarray(types)
    nframes, natoms = types.shape
    valid = np.repeat(types >= 0, 3, axis=1)
    valid_hessian = valid[:, :, None] & valid[:, None, :]
    # Different errors in every row/column catch masking just one Hessian axis.
    force_error = np.arange(valid.size).reshape(valid.shape) / 10 + 1
    force_error[:, 1::3] *= -1
    hessian_error = np.arange(valid_hessian.size).reshape(valid_hessian.shape) / 10 + 1
    force = np.where(valid, force_error, padding_error)
    hessian = np.where(valid_hessian, hessian_error, padding_error)
    atom_pref = np.arange(valid.size).reshape(valid.shape) + 1.0
    if zero_real_pref:
        atom_pref[valid] = 0.0
    labels = {
        "type": types,
        "box": np.tile(np.eye(3).reshape(1, 9), (nframes, 1)),
        "coord": np.zeros((nframes, natoms * 3)),
        "energy": np.full((nframes, 1), 6.0),
        "virial": np.full((nframes, 9), 4.0),
        "force": np.zeros_like(force),
        "hessian": np.zeros((nframes, (natoms * 3) ** 2)),
        "atom_pref": atom_pref,
        "find_energy": float(periodic),
        "find_force": find_force,
        "find_virial": float(periodic),
        "find_atom_pref": 1.0,
        "find_hessian": True,
    }
    outputs = {
        "force": force,
        "energy": np.full((nframes, 1), 2.0),
        "virial": np.full((nframes, 9), 1.0),
        "hessian": hessian,
    }

    def evaluate(rows: slice, detail: Path | None = None) -> dict:
        batch = {
            key: value[rows] if isinstance(value, np.ndarray) else value
            for key, value in labels.items()
        }
        expected = {"hessian"}
        if find_force or detail is not None:
            expected.add("force")
        if periodic or detail is not None:
            expected.update(("energy", "virial"))
        tester = EnergyTester(
            predict=predict_columns({k: v[rows] for k, v in outputs.items()}, expected),
            available_outputs=frozenset(outputs),
        )
        return tester.evaluate_chunk(
            SimpleNamespace(pbc=periodic, mixed_type=True),
            batch,
            ChunkContext("padding", detail),
        )

    errors = merge_weighted_errors([evaluate(slice(None), detail_file)])
    chunks = [evaluate(slice(i, i + 1)) for i in range(nframes)] if split else []
    return (
        errors,
        chunks,
        force_error[valid],
        hessian_error[valid_hessian],
        atom_pref[valid],
    )


@pytest.mark.parametrize(
    "types, padding_error",
    [
        ([[0, 0], [0, 0]], 0.0),
        ([[0, -1], [-1, 0]], 10.0),
        ([[0, 0], [-1, 0], [-1, -1]], np.nan),
    ],
)
def test_virtual_atom_metrics(types: list[list[int]], padding_error: float) -> None:
    """Padding cannot alter errors or their chunk/system aggregation weights."""
    errors, chunks, force, hessian, pref = _evaluate(types, padding_error, split=True)
    expected = {
        "mae_f": (np.mean(abs(force)), force.size),
        "rmse_f": (np.sqrt(np.mean(force**2)), force.size),
        "mae_h": (np.mean(abs(hessian)), hessian.size),
        "rmse_h": (np.sqrt(np.mean(hessian**2)), hessian.size),
        "mae_fw": (np.average(abs(force), weights=pref), pref.sum()),
        "rmse_fw": (np.sqrt(np.average(force**2, weights=pref)), pref.sum()),
    }
    for actual in (errors, merge_weighted_errors(chunks)):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_allclose(actual[key], value)
    if types[-1] == [-1, -1]:
        assert chunks[-1] == {}
        assert merge_weighted_errors([chunks[-1]]) == {}
        assert weighted_average(chunks) == pytest.approx(
            {key: value for key, (value, _) in expected.items()}
        )


def test_only_virtual_atoms_have_force_weights() -> None:
    """Preferences assigned only to padding do not create weighted metrics."""
    errors, chunks, *_ = _evaluate(
        [[0, -1], [-1, 0]], np.nan, zero_real_pref=True, split=True
    )
    assert errors.keys() == {"mae_f", "rmse_f", "mae_h", "rmse_h"}
    merged = merge_weighted_errors(chunks)
    assert merged.keys() == errors.keys()
    for key, value in errors.items():
        np.testing.assert_allclose(merged[key], value)


def test_missing_force_labels_do_not_report_force() -> None:
    """Absent force labels leave only the available Hessian metrics."""
    errors, *_ = _evaluate([[0, -1]], np.nan, find_force=0.0)
    assert errors.keys() == {"mae_h", "rmse_h"}


def test_extra_force_labels_do_not_request_metrics() -> None:
    """A shared dataset can carry labels outside an energy model's profile."""
    force = np.full((1, 6), 2.0)
    labels = {
        "type": np.array([[0, 1]]),
        "coord": np.zeros_like(force),
        "force": np.zeros_like(force),
        "find_force": 1.0,
        "force_mag": np.ones_like(force),
        "find_force_mag": 1.0,
        "atom_pref": np.array([[1.0, 2.0]]),
        "find_atom_pref": 1.0,
    }
    validation = ENERGY_FULL_VALIDATION_PROFILE.compute_system_metrics(
        {"force": force}, labels, False
    )
    validation = merge_weighted_errors([validation])
    assert validation == {"mae_f": (2.0, 6), "rmse_f": (2.0, 6)}

    # The test reader repeats each atomic weight across Cartesian components.
    labels["atom_pref"] = np.repeat(labels["atom_pref"], 3, axis=1)
    errors = EnergyTester(
        predict=predict_columns({"force": force}, {"force"}),
        available_outputs=frozenset({"force"}),
    ).evaluate_chunk(
        SimpleNamespace(mixed_type=True, pbc=False),
        labels,
        ChunkContext("energy", None),
    )
    assert merge_weighted_errors([errors]) == {
        **validation,
        "mae_fw": (2.0, 9),
        "rmse_fw": (2.0, 9),
    }


def test_missing_observations_and_singular_cell(tmp_path: Path) -> None:
    """A missing label, zero weight and undefined stress exclude different rows."""
    outputs = {
        "energy": np.array([[2.0], [4.0], [6.0]]),
        "force": np.array([[1.0, 2.0, np.nan], [0.0, 0.0, 0.0], [7.0, 7.0, 7.0]]),
        "virial": np.ones((3, 9)),
    }
    labels = {
        "type": np.zeros((3, 1), dtype=int),
        "coord": np.zeros((3, 3)),
        "box": np.stack([np.eye(3), np.zeros((3, 3)), 2 * np.eye(3)]),
        "energy": np.zeros((3, 1)),
        "force": np.zeros((3, 3)),
        "virial": np.zeros((3, 9)),
        "atom_pref": np.array([[1.0, 2.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        "find_energy": np.array([True, False, True]),
        "find_force": np.array([True, True, False]),
        "find_atom_pref": np.array([True, True, True]),
        "find_virial": np.array([True, True, False]),
    }
    tester = EnergyTester(
        predict=predict_columns(outputs, set(outputs)),
        available_outputs=frozenset(outputs),
    )
    batch = tester.evaluate_chunk(
        SimpleNamespace(pbc=True, mixed_type=True),
        labels,
        ChunkContext("test", tmp_path / "d"),
    )
    result = merge_weighted_errors([batch])
    assert result["rmse_e"] == pytest.approx((np.sqrt(20), 2))
    assert result["rmse_v"] == (1.0, 18)
    assert result["rmse_s"] == (1.0, 9)
    assert result["mae_fw"] == pytest.approx((5 / 6, 6))
    assert result["rmse_fw"] == pytest.approx((np.sqrt(9 / 6), 6))
    assert np.isnan(result["rmse_f"][0])
    energy = np.loadtxt(tmp_path / "d.e.out")
    np.testing.assert_equal(energy[:, 0], [0.0, np.nan, 0.0])
    np.testing.assert_equal(energy[:, 1:], outputs["energy"])
    stress = np.loadtxt(tmp_path / "d.s.out")
    np.testing.assert_equal(stress[0], np.repeat([0.0, -1.0], 9))
    assert np.isnan(stress[1]).all()
    assert np.isnan(stress[2, :9]).all()
    np.testing.assert_allclose(stress[2, 9:], -1 / 8)


def test_per_atom_metrics_match_details(tmp_path: Path) -> None:
    detail = tmp_path / "counts"
    types = np.array([[0, -1], [0, 1], [-1, -1]])
    validation = ENERGY_FULL_VALIDATION_PROFILE.compute_system_metrics(
        {"energy": np.full((3, 1), 2.0), "virial": np.ones((3, 9))},
        {
            "type": types,
            "energy": np.full((3, 1), 6.0),
            "virial": np.full((3, 9), 4.0),
            "find_energy": 1.0,
            "find_virial": 1.0,
        },
        True,
    )
    validation = merge_weighted_errors([validation])
    errors, chunks, *_ = _evaluate(
        types, 10.0, detail_file=detail, periodic=True, split=True
    )
    assert np.loadtxt(f"{detail}.f.out").shape == (6, 6)
    assert np.loadtxt(f"{detail}.h.out").shape == (108, 2)
    for key, ref, pred, size in [("e", 6, 2, 1), ("v", 4, 1, 9)]:
        rows = np.loadtxt(f"{detail}.{key}_peratom.out")
        expected = np.repeat(
            [[ref, pred], [ref / 2, pred / 2], [np.nan, np.nan]], size, axis=1
        )
        np.testing.assert_allclose(rows, expected)
        diff = rows[:2, 0] - rows[:2, size]
        for metric in ("mae", "rmse"):
            np.testing.assert_allclose(
                validation[f"{metric}_{key}_per_atom"], errors[f"{metric}_{key}a"]
            )
        for result in (errors, merge_weighted_errors(chunks)):
            np.testing.assert_allclose(
                result[f"mae_{key}a"], (np.mean(abs(diff)), 2 * size)
            )
            np.testing.assert_allclose(
                result[f"rmse_{key}a"], (np.sqrt(np.mean(diff**2)), 2 * size)
            )
            np.testing.assert_allclose(result[f"rmse_{key}"], (ref - pred, 3 * size))


def test_zero_weight_nan_does_not_corrupt_merge() -> None:
    """Zero-weight placeholders are ignored while observed NaNs are preserved."""
    merged = merge_weighted_errors(
        [
            {"mae_e": MetricTotal(np.nan, 0.0, "mean")},
            {"mae_e": MetricTotal(4.0, 2.0, "mean")},
        ]
    )
    assert merged == {"mae_e": (2.0, 2.0)}
    observed = merge_weighted_errors(
        [
            {"mae_e": MetricTotal(np.nan, 1.0, "mean")},
            {"mae_e": MetricTotal(4.0, 2.0, "mean")},
        ]
    )
    assert np.isnan(observed["mae_e"][0])
    assert observed["mae_e"][1] == 3.0
