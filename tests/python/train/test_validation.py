# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selection, aggregation and reporting of full validation metrics."""

import math
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.config.arguments.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
)
from deepmd.data.lmdb.source import (
    LmdbIndex,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    WeightedMetrics,
    merge_weighted_errors,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
)
from deepmd.train.loss.reduction import (
    BatchMetrics,
)
from deepmd.train.objective import (
    TrainingObjective,
)
from deepmd.train.reporting.selection import (
    FullValidator,
)
from deepmd.train.reporting.validation import (
    build_full_validators,
    compute_system_metrics,
)
from deepmd.train.reporting.validation_log import (
    validation_report,
)
from deepmd.train.tasks import (
    TrainingTask,
    get_additional_data_requirement,
)
from deepmd.train.update.ema import (
    ModelEMA,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.data.lmdb import (
    _array,
    _create_lmdb_with_system_ids,
    write_lmdb,
)
from ...cases.models.dpa4c import (
    _config,
)
from ...cases.training.checkpoint_guard import (
    publish_validation,
)
from ...cases.training.checkpoints import (
    model_params,
)


@pytest.fixture
def energy_model() -> torch.nn.Module:
    """Only the O and H biases contribute, with C excluded from the energy."""
    params = model_params()
    params["type_map"] = ["O", "H", "C"]
    params["descriptor"]["sel"] = [8, 6, 4]
    params["atom_exclude_types"] = [2]
    model = build(params).to(DEVICE).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return model


def test_validation_snapshot_uses_retained_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, energy_model: torch.nn.Module
) -> None:
    """Snapshotting the sampled split requires no second LMDB transaction."""
    monkeypatch.chdir(tmp_path)
    database = _create_lmdb_with_system_ids("valid.lmdb", [1, 1], [2, 3])
    small, large = (
        write_system(
            tmp_path / str(n),
            np.zeros(n, dtype=int),
            [{"coord": np.zeros((1, n, 3))}],
        )
        for n in (2, 4)
    )

    def snapshot(*paths: str) -> str:
        selection = DataSelection({"systems": list(paths), "batch_size": "filter:3"})
        with closing(selection.open(["O", "H"], training=False)) as data:
            task = TrainingTask(
                "Default", energy_model, EnergyLoss(1.0), validation_data=data
            )
            with patch.object(LmdbIndex, "transaction", side_effect=AssertionError):
                return task.validation_snapshot

    retained = snapshot(small, database)
    assert retained == snapshot(small, large, str(tmp_path / database))
    assert retained != snapshot(small)
    assert retained != snapshot(database)


def test_full_validation_inherits_comparison_and_records_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    energy_model: torch.nn.Module,
    request: pytest.FixtureRequest,
) -> None:
    """A missing virial changes neither observed values nor their normalization."""
    bias = energy_model.get_out_bias()
    bias[0, :, 0] = bias.new_tensor([1.0, -1.0, 0.0])
    frame = {
        "atom_types": _array(np.arange(3)),
        "coords": _array(np.eye(3)),
        "cells": _array(np.eye(3) * 10),
        "energies": _array(np.zeros(1)),
        "forces": _array(np.full((3, 3), 4.0)),
        "atom_ener_coeff": _array(np.array([1.0, -1.0, np.nan])),
    }
    skew = np.array([[0, 3, 0], [-3, 0, 0], [0, 0, 0]])
    path = write_lmdb(
        tmp_path / "valid.lmdb",
        {"nframes": 3, "frame_idx_fmt": "012d", "type_map": ["O", "H", "C"]},
        [
            {**frame, "virials": _array(skew + 1.0)},
            frame,
            {**frame, "virials": _array(skew + 3.0)},
        ],
    )
    data = DataSelection({"systems": path}).open(None, training=False)
    request.addfinalizer(data.close)
    loss = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        symm_virial=True,
        enable_atom_ener_coeff=True,
    )
    assert [item.key for item in loss.label_requirement] == ["force"]
    data.add_data_requirements(loss.label_requirement)
    task = TrainingTask("Default", energy_model, loss, validation_data=data)
    wrapper = TrainingObjective({task.key: task})
    params = {
        "full_validation": True,
        "ema_full_validation": True,
        "full_val_start": 0.0,
        "validation_freq": 1,
        "save_best": False,
        "full_val_file": str(tmp_path / "val.log"),
        "validation_metric": "F:MAE",
    }
    live, averaged = build_full_validators(
        validating_params=params,
        wrapper=wrapper,
        num_steps=2,
        rank=0,
        restart_training=True,
        checkpoint_dir=tmp_path,
        model_ema=ModelEMA(energy_model, decay=0.9),
    )

    # The signed O/H contribution is (1 - (-1)) / 2 for the EMA.
    # Raising the live O readout by two increases its per-atom error to two.
    oxygen = energy_model.get_fitting_net().nets[0].layers[-1].b
    with torch.no_grad():
        oxygen.fill_(2.0)
    online_version = oxygen._version
    for validator, budget, energy in (
        (live, 6, 2.0),
        (averaged, 9, 1.0),
        (live, 9, 2.0),
    ):
        monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", str(budget))
        validator.restore()
        result = publish_validation(validator, 1)
        assert result.selected_metric_value == 4.0
        assert result.metrics["rmse_e_per_atom"] == energy
        assert oxygen.item() == 2.0 and oxygen._version == online_version
        assert result.metrics["mae_s"] == pytest.approx(0.002)
        assert result.metrics["rmse_v_per_atom"] == pytest.approx(math.sqrt(5) / 3)
        content = validator.full_val_file.read_text()
        assert "symm_v=" not in content
        assert "SYMM_S_RMSE" in content
        assert "SYMM_S_MAE" in content
        assert "F_RMSE" in content and "FR_RMSE" not in content
    totals = merge_weighted_errors(live.compare(window) for window in live.batches)
    assert totals["mae_s"] == pytest.approx((0.002, 18))
    # A full report must not change how the original reader groups training labels.
    assert len(list(data.data_systems[0].iter_test(chunk_atoms=9))) == 1


def test_full_validation_checks_charge_before_ranking(tmp_path: Path) -> None:
    """A fractional charge must never reach the live or EMA checkpoint writer."""
    config = _config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    model = build(config).to(DEVICE)
    data = write_system(
        tmp_path / "charged",
        np.array([0, 1, 1]),
        [
            {
                "coord": np.stack([np.eye(3), np.eye(3)]),
                "charge_spin": np.array([[-100, 0], [1.0 + 1e-9, 1]]),
                "energy": np.zeros((2, 1)),
            }
        ],
        type_map=config["type_map"],
    )
    (Path(data) / "nopbc").touch()
    data = DataSelection({"systems": data}).open(None, training=False)
    task = TrainingTask("Default", model, EnergyLoss(1.0), validation_data=data)
    task.conditions = tuple(get_additional_data_requirement(model))
    validators = build_full_validators(
        validating_params={
            "full_validation": True,
            "ema_full_validation": True,
            "validation_freq": 1,
            "full_val_start": 0,
            "save_best": True,
            "full_val_file": str(tmp_path / "val.log"),
        },
        wrapper=TrainingObjective({task.key: task}),
        num_steps=1,
        rank=0,
        restart_training=False,
        checkpoint_dir=tmp_path,
        model_ema=ModelEMA(model, decay=0.9),
    )
    for validator in validators:
        validator.restore()
        with pytest.raises(RuntimeError, match="charge must be an integer"):
            publish_validation(validator, 1)
        assert not validator.topk_records


def test_energy_ranking_with_exclusions(
    tmp_path: Path, energy_model: torch.nn.Module
) -> None:
    """Unit atomic coefficients preserve energy rankings across unequal selections."""
    data = write_system(
        tmp_path / "mixed",
        np.zeros(2, dtype=int),
        [
            {
                "coord": np.array([[[0.0, 0, 0], [0, 0, 1]], [[0.0, 0, 0], [0, 1, 0]]]),
                "energy": np.zeros((2, 1)),
                "real_atom_types": np.array([[0, 2], [1, 1]]),
            }
        ],
        type_map=["O", "H", "C"],
    )
    (Path(data) / "nopbc").touch()
    data = DataSelection({"systems": data}).open(None, training=False)
    for enabled in (False, True):
        loss = EnergyLoss(1.0, enable_atom_ener_coeff=enabled)
        task = TrainingTask("Default", energy_model, loss, validation_data=data)
        live, _ = build_full_validators(
            validating_params={
                "full_validation": True,
                "validation_freq": 1,
                "full_val_start": 0,
                "save_best": True,
                "full_val_file": str(tmp_path / "val.log"),
            },
            wrapper=TrainingObjective({task.key: task}),
            num_steps=2,
            rank=0,
            restart_training=False,
            checkpoint_dir=tmp_path,
        )
        live.restore()
        bias = energy_model.get_out_bias()
        for step, offsets in enumerate(([4, 0, 0], [0, 3, 0]), 1):
            bias[0, :, 0] = bias.new_tensor(offsets)
            result = publish_validation(live, step)
            assert result.selected_metric_value == pytest.approx((2.0, 1.5)[step - 1])
        assert live.topk_records[0].step == 2


def test_multitask_without_full_validation_has_no_default_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabling full validation leaves each task's virial convention intact."""
    from deepmd.train.loop import (
        Trainer,
    )
    from deepmd.train.workflow import (
        resolve_training,
    )

    from ...cases.training.multitask import (
        _descriptor_se_e2_a,
        _make_multitask_config,
    )

    monkeypatch.chdir(tmp_path)
    script = _make_multitask_config(_descriptor_se_e2_a)
    script["loss_dict"]["model_1"]["symm_virial"] = True
    trainer = Trainer(*resolve_training(script))
    try:
        assert trainer.tasks["model_1"].loss.symm_virial
        assert not trainer.tasks["model_2"].loss.symm_virial
        assert trainer.full_validator is None
        assert trainer.ema_full_validator is None
    finally:
        trainer.close()


@pytest.mark.parametrize(
    "family,key,unit",
    [
        ("e", "rmse_e_per_atom", "meV/atom"),
        ("v", "rmse_v_per_atom", "meV/atom"),
        ("s", "rmse_s", "meV/Å³"),
    ],
)
def test_full_validation_symmetric_metric_labels(
    family: str, key: str, unit: str
) -> None:
    profile = ENERGY_FULL_VALIDATION_PROFILE
    selector = profile.resolve_metric(f"{family.upper()}:RMSE")
    assert selector == f"{family}:rmse"
    assert profile.metric_key_map[selector] == key
    for enabled in (False, True):
        prefix = "SYMM_" if enabled and family in {"v", "s"} else ""
        report = validation_report(profile, selector, symm_virial=enabled)
        assert report.metric_name == selector
        assert report.metric_key == key
        assert report.selected.label == prefix + family.upper()
        assert report.selected.kind == "RMSE"
        assert report.selected.unit == unit
        assert report.selected.scale == 1000.0
        header = report.format_header(step_width=4)
        assert f"{prefix}{family.upper()}_RMSE({unit})" in header
        assert (
            report.format_score(0.002)
            == f"{prefix}{family.upper()}:RMSE = 2.0000 {unit}"
        )
        row = report.format_row(1, {key: 0.002}, step_width=4)
        assert "2.0000" in row and "nan" in row


def test_mixed_labels_zero_and_nonfinite_validation_selection(tmp_path: Path) -> None:
    """Two unequal padded batches align sampled counts, full metrics and selection."""
    loss = EnergyLoss(
        1.0,
        start_pref_e=1.0,
        limit_pref_e=1.0,
        start_pref_f=1.0,
        limit_pref_f=1.0,
        start_pref_v=1.0,
        limit_pref_v=1.0,
    )
    b1 = np.array([[0, 1, -1], [0, 1, 1]], dtype=np.int32)
    b2 = np.array([[0, -1], [0, 1]], dtype=np.int32)

    def make_batch(
        atype: np.ndarray,
        e: tuple[tuple[float, float], tuple[float, float], tuple[bool, bool]]
        | None = None,
        f: tuple[float, tuple[bool, bool]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        nf, na = atype.shape
        pred_e, ref_e, find_e = e or ((0.0, 0.0), (math.nan, math.nan), (False, False))
        pred_f, find_f = f or (0.0, (False, False))
        pred = {
            "energy": np.array(pred_e, dtype=np.float64).reshape(nf, 1),
            "force": np.full((nf, na, 3), pred_f, dtype=np.float64),
            "virial": np.zeros((nf, 9), dtype=np.float64),
            "mask": atype >= 0,
        }
        labels = {
            "type": atype,
            "energy": np.array(ref_e, dtype=np.float64).reshape(nf, 1),
            "force": np.broadcast_to(
                np.where(np.asarray(find_f)[:, None, None], 0.0, np.nan), (nf, na, 3)
            ).copy(),
            "virial": np.full((nf, 9), np.nan, dtype=np.float64),
            "find_energy": np.asarray(find_e, dtype=bool),
            "find_force": np.asarray(find_f, dtype=bool),
            "find_virial": np.zeros(nf, dtype=bool),
        }
        return pred, labels

    def run_sampled(batches: list[tuple[dict, dict]]) -> dict[str, tuple[float, float]]:
        acc = WeightedMetrics()
        for pred, lab in batches:
            report = BatchMetrics(lab["type"])
            loss(1.0, lab["type"].shape[1], pred, lab, report=report)
            acc.merge(report.totals)
        return acc.result()

    def run_full(
        batches: list[tuple[dict, dict]],
    ) -> list[dict[str, MetricTotal]]:
        return [
            compute_system_metrics(ENERGY_FULL_VALIDATION_PROFILE, pred, lab, True)
            for pred, lab in batches
        ]

    def validator(
        batches: list[tuple[dict, dict]],
        metric: str,
        name: str,
        *,
        save_best: bool = False,
    ) -> FullValidator:
        validation = FullValidator(
            report=validation_report(ENERGY_FULL_VALIDATION_PROFILE, metric),
            batches=run_full(batches),
            compare=lambda batch: batch,
            validation_freq=1,
            save_best=save_best,
            state_store={},
            num_steps=1,
            start_step=1,
            rank=0,
            restart_training=False,
            checkpoint_dir=tmp_path / name,
            full_val_file=tmp_path / f"{name}.log",
        )
        validation.restore()
        return validation

    # Mixed missing labels, real zeros in batch 1 and nonzero errors in batch 2.
    b1_mixed = make_batch(
        b1, e=((4.0, 99.0), (4.0, math.nan), (True, False)), f=(0.0, (False, True))
    )
    b2_mixed = make_batch(
        b2, e=((2.0, 99.0), (0.0, math.nan), (True, False)), f=(2.0, (True, False))
    )
    mixed = [b1_mixed, b2_mixed]
    sampled = run_sampled(mixed)
    full = merge_weighted_errors(run_full(mixed))
    assert sampled["rmse_e"] == pytest.approx((math.sqrt(2.0), 2.0))
    assert full["rmse_e_per_atom"] == pytest.approx((math.sqrt(2.0), 2.0))
    assert full["mae_e_per_atom"] == pytest.approx((1.0, 2.0))
    assert sampled["rmse_f"] == pytest.approx((1.0, 12.0))
    assert full["rmse_f"] == pytest.approx((1.0, 12.0))
    assert full["mae_f"] == pytest.approx((0.5, 12.0))
    assert math.isnan(sampled["rmse_v"][0]) and sampled["rmse_v"][1] == 0.0
    assert "rmse_v_per_atom" not in full
    selected = publish_validation(
        validator(mixed, "E:RMSE", "mixed", save_best=True), 1, "ckpt"
    )
    assert selected is not None and selected.saved_best_path is not None
    assert selected.selected_metric_value == pytest.approx(math.sqrt(2.0))
    with pytest.raises(RuntimeError, match="unavailable on the validation dataset"):
        publish_validation(validator(mixed, "V:RMSE", "missing_v"), 1)

    # All-missing labels keep zero counts and no observed metrics.
    all_missing = run_sampled([make_batch(b1), make_batch(b2)])
    assert all(math.isnan(v) and c == 0.0 for v, c in all_missing.values())

    # Observed real-zero errors retain nonzero counts and select cleanly at 0.0.
    zeros = [
        b1_mixed,
        make_batch(
            b2, e=((0.0, 99.0), (0.0, math.nan), (True, False)), f=(0.0, (True, False))
        ),
    ]
    zero_res = run_sampled(zeros)
    assert (zero_res["rmse_e"], zero_res["rmse_f"], zero_res["rmse"]) == (
        (0.0, 2.0),
        (0.0, 12.0),
        (0.0, 6.0),
    )
    zero_sel = publish_validation(
        validator(zeros, "E:RMSE", "zero", save_best=True), 1, "ckpt"
    )
    assert zero_sel is not None and zero_sel.saved_best_path is not None
    assert zero_sel.selected_metric_value == 0.0

    # Observed non-finite errors keep count > 0 and fail distinctly from missing labels.
    for tag, nonfinite in (("nan", math.nan), ("inf", math.inf)):
        bad = [
            make_batch(b1),
            make_batch(b2, e=((nonfinite, 0.0), (0.0, math.nan), (True, False))),
        ]
        bad_res = run_sampled(bad)
        for key in ("rmse", "rmse_e"):
            value, count = bad_res[key]
            assert count == 1.0
            assert math.isnan(value) if math.isnan(nonfinite) else math.isinf(value)
        assert math.isnan(bad_res["rmse_f"][0]) and bad_res["rmse_f"][1] == 0.0
        # A finite force score cannot hide a failed energy diagnostic.
        with pytest.raises(RuntimeError, match="full validation MAE_E_PER_ATOM"):
            publish_validation(validator([b1_mixed, *bad], "F:RMSE", f"bad_{tag}"), 1)
