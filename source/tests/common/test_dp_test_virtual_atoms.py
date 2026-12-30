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

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
)
from deepmd.evaluation.reduction import (
    merge_weighted_errors,
    weighted_average,
)
from deepmd.infer import (
    DeepEval,
)
from deepmd.infer.model_test import (
    ChunkContext,
    EnerTester,
    build_tester,
)


def test_mixed_dipole_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batched tensor test follows each frame's selected atoms in input order."""
    params = {
        "type_map": ["H", "O"],
        "atom_exclude_types": [1],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut": 3.0,
            "rcut_smth": 2.0,
            "neuron": [2, 4],
            "axis_neuron": 2,
            "seed": 1,
        },
        "fitting_net": {
            "type": "dipole",
            "neuron": [4],
            "numb_aparam": 1,
            "seed": 12,
        },
    }
    path = tmp_path / "dipole.dp"
    save_dp_model(str(path), {"model": get_model(params).serialize()})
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
            errors = build_tester(dp, atomic=atomic).run(
                data, str(system), len(types), str(tmp_path / "detail")
            )
            np.testing.assert_allclose(
                errors["rmse"], (expected_rmse, 3 * counts.sum())
            )
            rows = (tmp_path / "detail.out").read_text().splitlines()[1:]
            for i, row in zip(np.flatnonzero(counts), rows, strict=True):
                pred = atoms[i, selected[i]].ravel() if atomic else frame[i]
                np.testing.assert_allclose(
                    np.fromstring(row, sep=" "), np.r_[pred + delta[i], pred]
                )


class _Evaluator:
    """Controlled predictions for testing metric reduction, not inference."""

    has_efield = False
    has_spin = False
    has_hessian = True

    def __init__(self, force, hessian):
        """Store the controlled force and Hessian predictions."""
        self.force = force
        self.hessian = hessian

    def get_dim_fparam(self):
        """Report that this evaluator needs no frame parameters."""
        return 0

    def get_dim_aparam(self):
        """Report that this evaluator needs no atom parameters."""
        return 0

    def has_chg_spin_ebd(self):
        """Keep charge/spin conditioning outside this metric-only evaluator."""
        return False

    def eval(self, coord, box, atype, **kwargs):
        """Return controlled predictions in the energy-model output order."""
        nframes = len(coord)
        return (
            np.full((nframes, 1), 2.0),
            self.force,
            np.full((nframes, 9), 1.0),
            self.hessian,
        )


def _evaluate(
    types,
    padding_error,
    *,
    detail_file=None,
    find_force=1.0,
    mixed_type=True,
    zero_real_pref=False,
    periodic=False,
):
    """Evaluate padding cases together and per frame for reduction checks."""
    types = np.asarray(types)
    nframes, natoms = types.shape
    valid = np.repeat(types >= 0, 3, axis=1)
    valid_hessian = valid[:, :, None] & valid[:, None, :]
    # Different errors in every row/column catch masking just one Hessian axis.
    force_error = np.arange(valid.size).reshape(valid.shape) / 10 + 1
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
    }
    context = ChunkContext("padding", detail_file, False, 0)
    tester = EnerTester(_Evaluator(force, hessian), atomic=False)
    data = SimpleNamespace(mixed_type=mixed_type, pbc=periodic)
    errors = tester.evaluate_chunk(data, labels, context)

    chunks = []
    for frame in range(nframes):
        frame_labels = {
            key: value[frame : frame + 1] if isinstance(value, np.ndarray) else value
            for key, value in labels.items()
        }
        frame_tester = EnerTester(
            _Evaluator(force[frame : frame + 1], hessian[frame : frame + 1]),
            atomic=False,
        )
        chunks.append(
            frame_tester.evaluate_chunk(
                data, frame_labels, ChunkContext("padding", None, False, frame)
            )
        )
    return (
        errors,
        chunks,
        force_error[valid],
        hessian_error[valid_hessian],
        atom_pref[valid],
    )


@pytest.mark.parametrize(
    "types",
    [
        [[0, 0], [0, 0]],
        [[0, -1], [-1, 0]],
        [[0, 0], [-1, 0]],
        [[-1, -1], [0, -1]],
    ],
)
@pytest.mark.parametrize("padding_error", [0.0, 10.0, np.nan])
def test_virtual_atom_metrics(types, padding_error):
    """Padding cannot alter errors or their chunk/system aggregation weights."""
    errors, chunks, force, hessian, pref = _evaluate(types, padding_error)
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
    # The same weights are also consumed by run-level, cross-system reduction.
    for key, value in weighted_average(chunks).items():
        np.testing.assert_allclose(value, expected[key][0])


def test_all_virtual_chunk_has_no_atom_metrics():
    """An all-padding chunk contributes no atom metrics or zero-weight values."""
    errors, chunks, *_ = _evaluate([[-1, -1]], np.nan)
    assert errors == {}
    assert merge_weighted_errors(chunks) == {}


def test_fixed_atom_types_broadcast_across_frames():
    """Fixed-type and mixed-type inputs select the same valid components."""
    mixed, *_ = _evaluate([[0, -1], [0, -1]], np.nan)
    fixed, *_ = _evaluate([[0, -1], [0, -1]], np.nan, mixed_type=False)
    assert mixed == fixed


def test_only_virtual_atoms_have_force_weights():
    """Preferences assigned only to padding do not create weighted metrics."""
    errors, chunks, *_ = _evaluate([[0, -1], [-1, 0]], np.nan, zero_real_pref=True)
    assert errors.keys() == {"mae_f", "rmse_f", "mae_h", "rmse_h"}
    for key, value in merge_weighted_errors(chunks).items():
        np.testing.assert_allclose(value, errors[key])


def test_missing_force_labels_do_not_report_force():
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
        {"force": force}, labels, 2, False
    )
    assert validation == {"mae_f": (2.0, 6), "rmse_f": (2.0, 6)}

    # The test reader repeats each atomic weight across Cartesian components.
    labels["atom_pref"] = np.repeat(labels["atom_pref"], 3, axis=1)
    errors = EnerTester(_Evaluator(force, None), atomic=False).evaluate_chunk(
        SimpleNamespace(mixed_type=True, pbc=False),
        labels,
        ChunkContext("energy", None, False, 0),
    )
    assert errors == {**validation, "mae_fw": (2.0, 9), "rmse_fw": (2.0, 9)}


def test_per_atom_metrics_match_details(tmp_path):
    detail = str(tmp_path / "counts")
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
        2,
        True,
    )
    errors, chunks, *_ = _evaluate(types, 10.0, detail_file=detail, periodic=True)
    assert np.loadtxt(detail + ".f.out").shape == (6, 6)
    assert np.loadtxt(detail + ".h.out").shape == (108, 2)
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


@pytest.mark.parametrize("metric", ["e", "v"])
def test_resume_per_atom_ranking(tmp_path, metric):
    from deepmd.train.selection import (
        FullValidator,
    )

    state = {
        "full_validation_metric": f"{metric}:mae",
        "full_validation_topk_records": [{"step": 1, "metric": 0.5}],
    }
    old = tmp_path / "best.ckpt-1.t-1.pt"
    old.write_bytes(b"original")

    def resume():
        return FullValidator(
            batches=(scores,),
            start_step=0,
            validating_params={
                "validation_metric": f"{metric}:mae",
                "full_validation": True,
                "validation_freq": 1,
                "full_val_start": 0.0,
                "full_val_file": tmp_path / "val.log",
            },
            state_store=state,
            num_steps=10,
            rank=0,
            restart_training=True,
            checkpoint_dir=tmp_path,
            best_checkpoint_suffix=".pt",
        )

    scores = ENERGY_FULL_VALIDATION_PROFILE.compute_system_metrics(
        {"energy": np.ones((2, 1)), "virial": np.ones((2, 9))},
        {
            "type": np.array([[0, -1], [0, 1]]),
            "energy": np.zeros((2, 1)),
            "virial": np.zeros((2, 9)),
            "find_energy": 1.0,
            "find_virial": 1.0,
        },
        2,
        True,
    )
    score = scores[f"mae_{metric}_per_atom"][0]
    assert score == pytest.approx(0.75)
    result = resume().run(
        step_id=2,
        display_step=2,
        lr=1e-3,
        save_checkpoint=lambda path, **kwargs: path.touch(),
    )
    assert result.saved_best_path == str(tmp_path / "best.ckpt.real_atoms-2.t-1.pt")
    assert resume().topk_records[0].step == 2
    assert old.read_bytes() == b"original"
