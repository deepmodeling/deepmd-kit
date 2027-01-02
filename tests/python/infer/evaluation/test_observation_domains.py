# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.infer import (
    DatasetSplit,
    evaluate_dataset,
    open_session,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    merge_weighted_errors,
)
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.cases.sources.lmdb import (
    _array,
    write_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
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
    _save_pt_checkpoint(build(params), params, path)


def test_property_with_tensor_name(tmp_path: Path) -> None:
    """A two-component property named dipole keeps its labels and frame sum."""
    path = tmp_path / "property.pt"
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
    frame = np.loadtxt(prefix + ".property.out")
    atoms = np.loadtxt(prefix + ".aproperty.out")
    np.testing.assert_array_equal(frame[-4:-2], [1, 2])
    np.testing.assert_array_equal(atoms[:, 4], [1, 0, 1])
    np.testing.assert_array_equal(atoms[[0, 2], -4:-2], [[1, 0], [0, 2]])
    assert np.isfinite(atoms[[0, 2], -2:]).all() and np.any(atoms[[0, 2], -2:])
    np.testing.assert_allclose(frame[-2:], atoms[[0, 2], -2:].sum(axis=0))

    report = evaluate_dataset(path, tmp_path, atomic=True)
    assert (report.model, report.task, report.output_kind, report.readout) == (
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


def test_data_task_definitions(tmp_path: Path) -> None:
    """The same name and storage width do not establish physical equivalence."""
    path = tmp_path / "property.pt"
    fitting = {"type": "property", "property_name": "dipole", "task_dim": 3}
    _save_readout(path, fitting)
    source = write_system(
        tmp_path,
        np.array([0, 1]),
        [{"coord": np.array([[0, 0, 0, 1, 0, 0]]), "dipole": np.zeros((1, 3))}],
    )
    (tmp_path / "nopbc").touch()
    script = tmp_path / "input.json"
    split = DatasetSplit(script, "validation")
    config = {"training": {"validation_data": {"systems": [source]}}}
    script.write_text(json.dumps(config))
    with open_session(path, device="cpu") as session:
        expected = evaluate_dataset(session, split)
        assert expected.metrics["rmse_property"].weight == 3
        for options, reason in (
            ({"type": "dipole"}, "xyz"),
            ({**fitting, "intensive": True}, "intensive=True"),
            ({**fitting, "task_dim": 2}, "axes=(2,)"),
        ):
            config["model"] = {"fitting_net": options}
            script.write_text(json.dumps(config))
            with pytest.raises(
                ValueError, match=r"dipole.*input.json.*Model task"
            ) as exc:
                evaluate_dataset(session, split, detail_file=tmp_path / "test")
            assert reason in str(exc.value)
            assert not (tmp_path / "test.property.out").exists()
        config["model"] = {"fitting_net": {**fitting, "property_name": "gap"}}
        script.write_text(json.dumps(config))
        assert evaluate_dataset(session, split).metrics == expected.metrics
        config["model"] = {"preset": "dpa4.5-nano-v20261111", "fitting_net": fitting}
        np.save(tmp_path / "set.000" / "real_atom_types.npy", [[0, 7]])
        script.write_text(json.dumps(config))
        assert evaluate_dataset(session, split).metrics == expected.metrics


@pytest.mark.parametrize(
    "key,kind,options",
    [
        ("atom_pref", "ener", {"limit_pref_pf": 1}),
        ("drdq", "ener", {"start_pref_gf": 1, "numb_generalized_coord": 1}),
        (
            "atom_ener_coeff",
            "ener",
            {"enable_atom_ener_coeff": True, "start_pref_e": 0, "limit_pref_e": 0},
        ),
        ("atomic_weight", "dipole", {"pref_atomic": 1, "enable_atomic_weight": True}),
    ],
)
def test_auxiliary_column_ownership(
    tmp_path: Path, key: str, kind: str, options: dict
) -> None:
    """Training and validation auxiliary fields cannot supply frame properties."""
    width = 6 if key == "drdq" else 2
    path = tmp_path / "property.pt"
    _save_readout(path, {"type": "property", "property_name": key, "task_dim": width})
    source = write_system(
        tmp_path,
        np.array([0, 1]),
        [{"coord": np.array([[0, 0, 0, 1, 0, 0]]), key: np.zeros((1, width))}],
    )
    (tmp_path / "nopbc").touch()
    config = {
        "model": {"fitting_net": {"type": kind}},
        "training": {"validation_data": {"systems": [source]}},
        "loss": options,
    }
    script = tmp_path / "input.json"
    script.write_text(json.dumps(config))
    split = DatasetSplit(script, "validation")
    with open_session(path, device="cpu") as session:
        with pytest.raises(ValueError, match=key):
            evaluate_dataset(session, split)
        config["loss"] = {}
        script.write_text(json.dumps(config))
        assert evaluate_dataset(session, split).metrics["mae_property"].weight == width


def test_shared_condition_width(tmp_path: Path) -> None:
    """A parameter-free analytical term does not constrain the shared width."""
    path = tmp_path / "energy.pt"
    _save_readout(path, {"type": "ener", "numb_fparam": 1})
    source = write_system(
        tmp_path,
        np.array([0, 1]),
        [
            {
                "coord": np.array([[0, 0, 0, 1, 0, 0]]),
                "fparam": np.zeros((1, 1)),
                "force": np.zeros((1, 6)),
                "atom_pref": np.array([[3.0, 0.0]]),
            }
        ],
    )
    (tmp_path / "nopbc").touch()
    fitting = {"type": "ener", "numb_fparam": 1}
    terms = [{"type": "pairtab", "tab_file": "unused"}, {"fitting_net": fitting}]
    config = {
        "model": {"type": "linear_ener", "models": terms},
        "loss": {"start_pref_pf": 1, "limit_pref_pf": 0},
        "training": {"validation_data": {"systems": [source]}},
    }
    script = tmp_path / "input.json"
    script.write_text(json.dumps(config))
    split = DatasetSplit(script, "validation")
    with open_session(path, device="cpu") as session:
        report = evaluate_dataset(session, split)
        assert report.metrics["mae_f"].weight == 6
        assert report.metrics["mae_fw"].weight == 9
        fitting["numb_fparam"] = 3
        script.write_text(json.dumps(config))
        with pytest.raises(ValueError, match=r"fparam.*condition.*Model task"):
            evaluate_dataset(session, split)
        terms.append({"fitting_net": {"numb_fparam": 1}})
        script.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="disagree on the fparam dimension"):
            evaluate_dataset(session, split)


@pytest.mark.parametrize(
    "kind,label,width", [("dipole", "dipole", 3), ("polar", "polarizability", 9)]
)
def test_compact_tensor_data_task(
    tmp_path: Path, kind: str, label: str, width: int
) -> None:
    """The data task selects observed elements independently of the model."""
    path = tmp_path / "model.pt"
    _save_readout(path, {"type": kind})
    coord = np.array([[0.0, 0, 0], [1, 0, 0]])
    types = np.array([0, 1])
    values = np.arange(width, dtype=float)
    array = write_system(
        tmp_path / "npy",
        types,
        [
            {
                "coord": coord[None],
                f"atom_{label}": values[None],
                f"atomic_{label}": values[None] + 10,
            }
        ],
    )
    (Path(array) / "nopbc").touch()
    db = write_lmdb(
        tmp_path / "test.lmdb",
        {"nframes": 1, "frame_idx_fmt": "012d", "system_info": {"natoms": [1, 1]}},
        [
            {
                "coords": _array(coord),
                "atom_types": _array(types),
                f"atomic_{label}": _array(values),
            }
        ],
    )
    script = tmp_path / "input.json"
    branches = {
        "oxygen": {"atom_exclude_types": [1], "model_branch_alias": ["O"]},
        "hydrogen": {"atom_exclude_types": [0]},
        "unused": {"preset": "unknown"},
    }
    config = {
        "model": {
            "shared_dict": {"elements": ["O", "H"], "head": {"type": kind}},
            "type_map": "elements",
            "fitting_net": "head:0",
            "model_dict": branches,
        },
        "training": {
            "data_dict": {
                name: {"training_data": {"systems": [array, db]}} for name in branches
            }
        },
    }
    script.write_text(json.dumps(config))
    split = DatasetSplit(script, "training")
    with open_session(path, device="cpu") as session:
        with pytest.raises(ValueError, match="selected elements"):
            evaluate_dataset(session, array, atomic=True)
        prefix = tmp_path / "details"
        for task, slot in (("O", 0), ("hydrogen", 1)):
            report = evaluate_dataset(
                session, split, data_task=task, atomic=True, detail_file=prefix
            )
            rows = np.loadtxt(f"{prefix}.{kind}.out")
            np.testing.assert_array_equal(rows[:, 3], rows[:, 2] == slot)
            np.testing.assert_array_equal(rows[:, 4], [0, 1, 0, 1])
            np.testing.assert_array_equal(rows[:, 5], rows[:, 3] * rows[:, 4])
            np.testing.assert_array_equal(
                rows[slot::2, 6 : 6 + width], np.tile(values, (2, 1))
            )
            if slot:
                assert report.metrics["rmse"].weight == 2 * width
            else:
                assert not report.metrics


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
    path = tmp_path / "model.pt"
    _save_readout(path, fitting)
    coord = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    types = np.array([0, 1])
    with open_session(path) as model:
        outputs = model.predict(
            AtomicFrames(coord, types), outputs=(name, f"atom_{name}")
        )
        target = outputs[name].ravel()
        # H contributes to the frame sum. The excluded O has no atomic label.
        atoms = outputs[f"atom_{name}"].reshape(2, -1).copy()
        atoms[0] += 2
        atoms[1] = np.nan
        key = "atom_ener" if name == "energy" else f"atom_{name}"
        array = tmp_path / "npy"
        folder = array / "set.000"
        folder.mkdir(parents=True)
        (array / "type.raw").write_text("0 1")
        (array / "nopbc").touch()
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
        for source in (array, db):
            prefix = tmp_path / "detail"
            report = evaluate_dataset(model, source, atomic=True, detail_file=prefix)
            errors = report.sources[0].metrics
            mae = errors[f"mae_{metric}"]
            assert (mae.value, mae.weight) == pytest.approx((2.0, target.size))
            if name == "dos":
                assert all(m.unit is None for m in errors.values())
            if name == "type":
                assert errors["mae_property"].value == pytest.approx(0.0, abs=1e-12)
                frame = np.loadtxt(f"{prefix}.property.out")
                np.testing.assert_allclose(frame[-4:-2], target)
                atom = np.loadtxt(f"{prefix}.aproperty.out")
                np.testing.assert_allclose(atom[0, -4:-2], atoms[0])


@pytest.mark.parametrize(
    "kind,label,width", [("dipole", "dipole", 3), ("polar", "polarizability", 9)]
)
def test_tensor_without_contributing_types(
    tmp_path: Path, kind: str, label: str, width: int
) -> None:
    """An empty atomic selection leaves a measured zero frame tensor valid."""
    path = tmp_path / f"{kind}.pt"
    _save_readout(path, {"type": kind}, excluded=(0, 1))
    folder = tmp_path / "set.000"
    folder.mkdir()
    (tmp_path / "type.raw").write_text("0 1")
    (tmp_path / "nopbc").touch()
    np.save(folder / "coord.npy", [[0.0, 0, 0, 1, 0, 0]])
    np.save(folder / f"atom_{label}.npy", np.ones((1, 2 * width)))
    np.save(folder / f"{label}.npy", np.zeros((1, width)))

    with open_session(path) as model:
        atoms = evaluate_dataset(model, tmp_path, atomic=True)
        frame = evaluate_dataset(model, tmp_path)
    assert not atoms.sources[0].metrics and not atoms.metrics
    metrics = frame.sources[0].metrics
    assert metrics.keys() == {"mae", "rmse"}
    assert (metrics["rmse"].value, metrics["rmse"].weight) == (0.0, width)


def test_mixed_dipole_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batched tensor test follows each frame's selected atoms in input order."""
    path = tmp_path / "dipole.pt"
    _save_readout(path, {"type": "dipole", "numb_aparam": 1})
    types = np.array([[1, 1, -1], [0, 0, 1], [0, 1, 0], [1, 0, -1]])
    coord = np.tile([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.1, 0.3]], (4, 1, 1))
    aparam = np.arange(types.size).reshape(types.shape) / 10
    with open_session(path) as dp:
        atoms = dp.predict(
            AtomicFrames(coord, types, conditions={"aparam": aparam[..., None]}),
            outputs=("dipole",),
            batch_size=1,
        )["dipole"]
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
            report = evaluate_dataset(
                path, system, atomic=atomic, detail_file=tmp_path / "detail"
            )
            error = report.metrics["rmse"]
            np.testing.assert_allclose(
                (error.value, error.weight), (expected_rmse, 3 * counts.sum())
            )
            rows = np.loadtxt(tmp_path / "detail.dipole.out")
            if atomic:
                np.testing.assert_array_equal(rows[:, 4], selected.ravel())
                rows = rows[selected.ravel()]
                pred = atoms[selected]
                ref = atomic_labels[selected]
            else:
                pred, ref = frame, frame + delta
            np.testing.assert_allclose(rows[:, -6:], np.column_stack((ref, pred)))

    report = evaluate_dataset(path, [system], atomic=False)
    assert (report.task, report.output_kind, report.readout) == (
        None,
        "dipole",
        "dipole",
    )
    assert report.sources[0].metrics.keys() == {"mae", "rmse", "rmse_sqrtn", "rmse_n"}
    assert report.metrics.keys() == {"mae", "rmse"}
    assert all(m.unit is None for m in report.sources[0].metrics.values())


def test_physical_denominators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both Hessian axes and all per-site comparisons exclude virtual slots."""
    types = np.array([[0, -1, 1], [-1, 1, -1], [-1, -1, -1]])
    coords = np.tile([[0.0, 0, 0], [0, 1.2, 0], [2.2, 0.1, 0]], (3, 1, 1))
    cell = np.repeat((np.eye(3) * 18.0)[None], len(types), axis=0)
    real = types >= 0
    weights = np.array([[3.0, np.nan, 0], [0, 2, 0], [0, 0, 0]])
    with open_session(REFERENCE / "pt_expt" / "trained.pt", device="cpu") as session:
        frames = AtomicFrames(coords, types, pbc=True, cell=cell)
        outputs = session.predict(
            frames, outputs=("energy", "force", "virial", "hessian")
        )
        force_error = np.arange(types.size * 3, dtype=np.float64).reshape(
            *types.shape, 3
        )
        matrices = np.full((len(types), 9, 9), np.nan)
        residual = np.arange(81, dtype=np.float64).reshape(9, 9)
        expected = []
        for i, mask in enumerate(real):
            axes = np.repeat(mask, 3)
            block = residual[np.ix_(axes, axes)]
            expected.extend(block.ravel())
            matrices[i][np.ix_(axes, axes)] = outputs["hessian"][i] + block
        folder = tmp_path / "set.000"
        folder.mkdir()
        (tmp_path / "type.raw").write_text("0 0 0")
        for key, value in {
            "real_atom_types": types,
            "coord": coords,
            "box": cell,
            "energy": outputs["energy"] + 4,
            "virial": outputs["virial"] + 3,
            "force": np.where(real[..., None], outputs["force"] + force_error, np.nan),
            "force_mag": force_error,
            "atom_pref": weights,
            "hessian": matrices,
        }.items():
            np.save(folder / f"{key}.npy", value)
        for budget in (81, 1_000_000):
            monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", str(budget))
            report = evaluate_dataset(
                session, tmp_path, detail_file=tmp_path / "counts"
            )
            metrics = report.metrics
            assert "mae_fm" not in metrics
            for token, values, weight in (
                ("e", [4, 4, 4], 3),
                ("ea", [2, 4], 2),
                ("va", [1.5, 3], 18),
                ("h", expected, 45),
                ("f", force_error[real], 9),
            ):
                error = np.asarray(values)
                for key, mean in (
                    ("mae", abs(error).mean()),
                    ("rmse", np.sqrt((error**2).mean())),
                ):
                    metric = metrics[f"{key}_{token}"]
                    assert (metric.value, metric.weight) == pytest.approx(
                        (mean, weight)
                    )
            fw = metrics["rmse_fw"]
            squared = np.average(
                (force_error[real] ** 2).mean(axis=1), weights=weights[real]
            )
            assert (fw.value, fw.weight) == pytest.approx((np.sqrt(squared), 15))
        rows = np.genfromtxt(tmp_path / "counts.f.out", names=True, skip_header=2)
        np.testing.assert_array_equal(rows["valid"], real.ravel())
        np.testing.assert_equal(rows["weight"][rows["valid"] == 1], weights[real])
        matrix = np.genfromtxt(tmp_path / "counts.h.out", names=True, skip_header=2)
        np.testing.assert_equal(matrix["frame"], [0] * 36 + [1] * 9)
        np.testing.assert_allclose(matrix["data_h"] - matrix["pred_h"], expected)
        np.testing.assert_allclose(matrix["row"] * 9 + matrix["column"], expected)
        rows = np.loadtxt(tmp_path / "counts.e_peratom.out")
        np.testing.assert_equal(rows[:, 4], [1, 1, 0])
        assert np.isnan(rows[-1, -2:]).all()
        np.save(folder / "atom_pref.npy", np.zeros_like(weights))
        assert "mae_fw" not in evaluate_dataset(session, tmp_path).metrics
        (folder / "force.npy").unlink()
        assert "mae_f" not in evaluate_dataset(session, tmp_path).metrics


def test_nonfinite_observation_reports_original_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ignored placeholders are distinct from a corrupt measured value."""
    (tmp_path / "type.raw").write_text("0 1")
    (tmp_path / "nopbc").touch()
    folder = tmp_path / "set.000"
    folder.mkdir()
    np.save(folder / "coord.npy", np.tile([[0.0, 0, 0, 1.5, 0, 0]], (3, 1)))
    np.save(folder / "energy.npy", [0.0, np.nan, np.nan])
    np.save(folder / "frame_mask.npy", [1, 0, 1])
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "2")
    with pytest.raises(ValueError, match=r"energy.*frame 2"):
        evaluate_dataset(REFERENCE / "pt_expt" / "trained.pt", tmp_path)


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


@pytest.mark.parametrize("symmetric", [False, True])
def test_metrics_and_details_share_projection(tmp_path: Path, symmetric: bool) -> None:
    """An antisymmetric label perturbation disappears only under projection."""
    coord = np.array([[0.0, 0, 0], [2.5, 0.2, 0]])
    cell = np.eye(3) * 15
    (tmp_path / "type.raw").write_text("0 1")
    data = tmp_path / "set.000"
    data.mkdir()
    np.save(data / "coord.npy", coord[None])
    np.save(data / "box.npy", cell[None])
    with infer.open_session(REFERENCE / "pt_expt" / "trained.pt") as session:
        frames = AtomicFrames(coord, np.array([0, 1]), pbc=True, cell=cell)
        prediction = session.predict(frames, outputs=("virial",))["virial"][0]
        delta = np.array([[0.0, 3.0, 0], [-1.0, 0, 0], [0, 0, 0]])
        reference = prediction + delta
        np.save(data / "virial.npy", reference[None])
        report = infer.evaluate_dataset(
            session, tmp_path, symm_virial=symmetric, detail_file=tmp_path / "detail"
        )
    if symmetric:
        reference = (reference + reference.T) / 2
        prediction = (prediction + prediction.T) / 2
        delta = (delta + delta.T) / 2
    for suffix, scale in (("v", 1.0), ("s", -1 / 15**3)):
        path = tmp_path / f"detail.{suffix}.out"
        assert ("symm_v=1" in path.read_text()) == symmetric
        np.testing.assert_allclose(
            np.loadtxt(path)[-18:], scale * np.r_[reference.ravel(), prediction.ravel()]
        )
        error = report.metrics[f"rmse_{suffix}"]
        assert (error.value, error.weight) == pytest.approx(
            (np.sqrt(np.mean((delta * scale) ** 2)), 9)
        )
