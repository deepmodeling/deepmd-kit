# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
import math
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.checkpoint import (
    read,
)
from deepmd.data.lmdb.source import (
    LmdbIndex,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    WeightedMetrics,
    merge_weighted_errors,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
)
from deepmd.train.options.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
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
from deepmd.train.sampling.delivery.batch import (
    Batch,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from deepmd.train.session.ema import (
    ModelEMA,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.objective import (
    TrainingObjective,
)
from deepmd.train.session.step import (
    TrainStepResult,
)
from deepmd.train.session.tasks import (
    TrainingTask,
    get_additional_data_requirement,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.model_inputs.dpa4c import (
    _config,
)
from tests.cases.model_inputs.se_a import (
    model_params,
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    _array,
    _create_lmdb_with_system_ids,
    training_array,
    training_frame,
    write_lmdb,
    write_mixed_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.support.training.publication import (
    publish_validation,
)


@pytest.fixture
def energy_model() -> torch.nn.Module:
    """Only the O and H biases contribute, with C excluded from the energy."""
    params = model_params()
    params["type_map"] = ["O", "H", "C"]
    params["descriptor"]["sel"] = [8, 6, 4]
    params["atom_exclude_types"] = [2]
    model = build(params).to(default_device()).eval()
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
    model = build(config).to(default_device())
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
    from deepmd.train.session.loop import (
        Trainer,
    )
    from deepmd.train.session.workflow import (
        resolve_training,
    )
    from tests.cases.training.multitask import (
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


def test_ema_full_validation_selects_its_own_best(
    water: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live and averaged weights have independent rankings and validation logs."""
    monkeypatch.setenv("DP_TF32_INFER", "invalid")
    monkeypatch.setenv("DP_AMP_INFER", "invalid")
    water["training"].update(numb_steps=3, save_freq=2, enable_ema=True)
    water["loss"]["symm_virial"] = True
    water["validating"] = {
        "full_validation": True,
        "ema_full_validation": True,
        "validation_freq": 1,
        "validation_metric": "E:MAE",
        "full_val_start": 0.0,
        "save_best": True,
        "max_best_ckpt": 1,
    }
    config, _ = resolve_training(water)
    trainer = Trainer(copy.deepcopy(config))

    class Scores:
        def __init__(self, *metrics: float) -> None:
            self.metrics = iter(metrics)

        def __call__(self, batch: object) -> dict[str, MetricTotal]:
            return {"mae_e_per_atom": MetricTotal(next(self.metrics), 1.0)}

    trainer.full_validator.batches = trainer.ema_full_validator.batches = (None,)
    trainer.full_validator.compare = Scores(1.0, 3.0, 4.0)
    trainer.ema_full_validator.compare = Scores(2.0, 0.5, 4.0)
    trainer.run()

    for path in (Path("val.log"), Path("val_ema.log")):
        assert len(np.loadtxt(path, ndmin=2)) == 3
    records = "full_validation_topk_records"
    (live_record,) = trainer.wrapper.train_infos[records]
    (ema_record,) = trainer.checkpoints.ema_validation_state[records]
    assert (live_record["metric"], live_record["step"]) == (1.0, 1)
    assert (ema_record["metric"], ema_record["step"]) == (0.5, 2)
    (ema_path,) = Path.cwd().glob("best_ema.ckpt.*.pt")
    (live_path,) = Path.cwd().glob("best.ckpt.*.pt")
    assert ema_path.name == f"best_ema.ckpt.{ema_record['file_id']}-2.t-1.pt"
    assert live_path.name == f"best.ckpt.{live_record['file_id']}-1.t-1.pt"
    progress = read(live_path, include_progress=True).progress
    assert progress is not None
    (first_ema,) = progress["ema"]["validation_state"][records]
    assert (first_ema["metric"], first_ema["step"]) == (2.0, 1)
    best_ema = read(ema_path, include_progress=True)
    periodic_ema = read("model_ema.ckpt-2.pt", include_progress=True)
    for saved_ema in (best_ema, periodic_ema):
        assert saved_ema.progress == {}
        info = saved_ema.state["_extra_state"]["train_infos"]
        assert info["step"] == 2 and info[records] == [ema_record]
    assert best_ema.state.keys() == periodic_ema.state.keys()
    for key, value in periodic_ema.state.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                best_ema.state[key], value, rtol=0, atol=0, msg=key
            )

    # Neither candidate enters the ranking at the final save.
    final = read("model.ckpt.pt", include_progress=True)
    final_ema = read("model_ema.ckpt.pt", include_progress=True)
    ranking = final.progress["ema"]["validation_state"]
    assert ranking[records] == [ema_record]
    assert final_ema.progress == {}
    assert final_ema.state["_extra_state"]["train_infos"] == {**ranking, "step": 3}

    regular = TrainingSource.load(restart_model="model.ckpt-3.pt")
    replay = copy.deepcopy(config)
    replay["training"]["disp_freq"] = 7
    restored = Trainer(*resolve_training(replay, regular))
    try:
        for validator, saved in (
            (restored.full_validator, live_record),
            (restored.ema_full_validator, ema_record),
        ):
            assert validator.state_store[records] == [saved]
            (best,) = validator.topk_records
            assert best.metric == saved["metric"]
            assert best.step == saved["step"]
            assert best.file_id == saved["file_id"]
    finally:
        restored.close()

    # A different virial convention invalidates both rankings without
    # disowning the retained files from the original run.
    changed = copy.deepcopy(config)
    changed["loss"]["symm_virial"] = False
    alternate = Trainer(
        *resolve_training(changed, TrainingSource.load(restart_model="model.ckpt-3.pt"))
    )
    try:
        assert not alternate.full_validator.topk_records
        assert not alternate.ema_full_validator.topk_records
        assert live_path.is_file() and ema_path.is_file()
    finally:
        alternate.close()

    # The live snapshot predates eviction of the first EMA checkpoint. Its
    # missing record must leave a vacancy even for a worse validation score.
    saved_ema = ema_path.read_bytes()
    config["training"]["save_ckpt"] = "replay.ckpt"
    resumed = Trainer(
        *resolve_training(config, TrainingSource.load(restart_model=str(live_path)))
    )
    assert ema_path.read_bytes() == saved_ema
    assert resumed.wrapper.train_infos[records] == [{**live_record, "protected": True}]
    assert resumed.checkpoints.ema_validation_state[records] == []
    for validator in (resumed.full_validator, resumed.ema_full_validator):
        validator.batches = (None,)
        validator.compare = Scores(3.0, 4.0)
    resumed.run()
    assert ema_path.read_bytes() == saved_ema
    (replacement,) = resumed.checkpoints.ema_validation_state[records]
    assert (replacement["metric"], replacement["step"]) == (3.0, 2)
    assert replacement["file_id"] != ema_record["file_id"]


def test_ema_validation_without_averaging(water: dict) -> None:
    water["validating"] = {
        "ema_full_validation": True,
        "validation_freq": 1,
        "full_val_start": 0.0,
    }
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    assert trainer.full_validator is None
    assert trainer.ema_full_validator is None
    trainer.close()


def test_sampled_validation_missing_zero_and_nonfinite_in_training_loop(
    tmp_path: Path,
    training_config: dict[str, Any],
    tensorboard_writer: Mock,
) -> None:
    """Sampled validation keeps real counts across missing, zero and non-finite batches."""
    training_config["training"].update(
        numb_steps=1,
        disp_freq=1,
        save_freq=0,
        tensorboard=True,
    )
    training_config["training"]["validation_data"]["numb_btch"] = 2

    def make_batches(trainer: Any, mode: str) -> list[Batch]:
        raw = [trainer.next_batch(is_train=False), trainer.next_batch(is_train=False)]
        task = trainer.tasks["Default"]
        natoms = [int((batch.inputs["atype"] >= 0).sum()) for batch in raw]
        assert all(count > 0 for count in natoms)
        outputs: list[dict[str, torch.Tensor]] = []
        if mode == "zero":
            for batch in raw:
                outputs.append(
                    forward_graph(
                        task.model,
                        **batch.inputs,
                        request=frozenset(("energy", "force")),
                    )
                )

        batches: list[Batch] = []
        for idx, batch in enumerate(raw):
            labels = {
                k: v.clone() if torch.is_tensor(v) else v
                for k, v in batch.labels.items()
            }
            if mode == "missing":
                labels["energy"] = torch.full_like(labels["energy"], math.nan)
                labels["force"] = torch.full_like(labels["force"], math.nan)
                labels["find_energy"] = 0.0
                labels["find_force"] = 0.0
            elif mode == "zero":
                if idx == 0:
                    labels["energy"] = outputs[idx]["energy"].detach().clone()
                    labels["find_energy"] = 1.0
                    labels["force"] = torch.full_like(labels["force"], math.nan)
                    labels["find_force"] = 0.0
                else:
                    labels["energy"] = torch.full_like(labels["energy"], math.nan)
                    labels["find_energy"] = 0.0
                    labels["force"] = outputs[idx]["force"].detach().clone()
                    labels["find_force"] = 1.0
            elif mode == "nonfinite":
                if idx == 0:
                    labels["energy"] = torch.full_like(labels["energy"], math.nan)
                    labels["force"] = torch.full_like(labels["force"], math.nan)
                    labels["find_energy"] = 0.0
                    labels["find_force"] = 0.0
                else:
                    labels["energy"] = torch.full_like(labels["energy"], math.nan)
                    labels["find_energy"] = 1.0
                    labels["force"] = torch.full_like(labels["force"], math.nan)
                    labels["find_force"] = 0.0
            batches.append(Batch(batch.inputs, labels))
        return batches

    trainer = Trainer(training_config)
    missing_batches = make_batches(trainer, "missing")
    trainer.train_step = Mock(
        return_value=TrainStepResult("Default", 0, 1e-3, step_applied=False)
    )
    with (
        patch.object(trainer, "next_batch", side_effect=missing_batches),
        patch.object(trainer, "save_checkpoint"),
    ):
        trainer.run()
    rows = [
        line.split()
        for line in (tmp_path / "lcurve.out").read_text().splitlines()
        if not line.startswith("#")
    ]
    assert len(rows) == 1
    assert all(math.isnan(float(cell)) for cell in rows[0][1:-1])
    assert {call.args[0] for call in tensorboard_writer.add_scalar.call_args_list} == {
        "train/learning_rate",
        "train/interval_seconds",
    }

    # Mixed missing + real-zero batches retain real effective counts and log 0.0.
    tensorboard_writer.reset_mock()
    trainer = Trainer(training_config)
    try:
        trainer.wrapper.eval()
        zero_batches = make_batches(trainer, "zero")
        n_frames_0 = zero_batches[0].inputs["atype"].shape[0]
        n_atoms_0 = int((zero_batches[0].inputs["atype"] >= 0).sum())
        n_atoms_1 = int((zero_batches[1].inputs["atype"] >= 0).sum())
        with patch.object(trainer, "next_batch", side_effect=zero_batches):
            stats = trainer.evaluate_validation(trainer.tasks["Default"], 1e-3)
        assert stats is not None
        assert stats["rmse_e"] == (0.0, float(n_frames_0))
        assert stats["rmse_f"] == (0.0, float(3 * n_atoms_1))
        assert stats["rmse"] == (0.0, float(n_atoms_0 + n_atoms_1))
        trainer.train_step = Mock(
            return_value=TrainStepResult("Default", 0, 1e-3, step_applied=False)
        )
        with patch.object(trainer, "next_batch", side_effect=zero_batches):
            trainer.run()
        written = {
            call.args[0]: call.args[1]
            for call in tensorboard_writer.add_scalar.call_args_list
            if "/validation/" in call.args[0]
        }
        assert written == {
            "Default/validation/rmse_e": 0.0,
            "Default/validation/rmse_f": 0.0,
            "Default/validation/rmse": 0.0,
        }
    finally:
        trainer.close()

    training_config["training"]["save_dir"] = "invalid"
    trainer = Trainer(training_config)
    tensorboard_writer.reset_mock()
    bad_batches = make_batches(trainer, "nonfinite")
    trainer.train_step = Mock(
        return_value=TrainStepResult("Default", 0, 1e-3, step_applied=False)
    )
    with (
        patch.object(trainer, "next_batch", side_effect=bad_batches),
        pytest.raises(RuntimeError, match="NaN detected at batch 1: validation RMSE"),
    ):
        trainer.run()
    tensorboard_writer.add_scalar.assert_not_called()
    assert not (tmp_path / "invalid" / "model.ckpt-1.pt").exists()


@pytest.mark.parametrize("full", [False, True], ids=["sampled", "full"])
def test_validation_identifies_the_observed_source_frame(
    tmp_path: Path, training_config: dict[str, Any], full: bool
) -> None:
    """Diagnostic rows survive sampling, atom-count groups and masked placeholders."""
    database = tmp_path / "valid.lmdb"
    sizes = [3, 4, 3, 4, 3, 4]
    rows = [training_frame(size, i) for i, size in enumerate(sizes)]
    for i in (0, 4):
        rows[i]["forces"] = training_array(np.full((sizes[i], 3), np.nan))
    rows[0]["find_force"] = 0
    write_mixed_lmdb(database, sizes, rows)
    training = training_config["training"]
    training.update(numb_steps=1, disp_training=not full, disp_freq=1)
    systems = [str(database)]
    if full:
        systems.insert(0, str(tmp_path / "data"))
        training_config["validating"].update(
            full_validation=True, validation_freq=1, full_val_start=0.0
        )
    training["validation_data"].update(systems=systems, batch_size=1, numb_btch=6)
    with (
        closing(Trainer(training_config)) as trainer,
        pytest.raises(RuntimeError) as err,
    ):
        trainer.run()
    message = str(err.value)
    assert (
        f"Rank 0, task 'Default', source {int(full)} ({database}), frame 4" in message
    )
    assert "MAE_F" in message if full else "RMSE_F" in message
    assert not list(tmp_path.glob("*.pt"))


def test_omitted_property_metrics_still_validate_observations(
    tmp_path: Path, training_config: dict[str, Any]
) -> None:
    """A hidden column cannot turn an observed invalid value into a missing label."""
    for directory in (tmp_path / "data").glob("set.*"):
        np.save(directory / "gap.npy", np.arange(2, dtype=np.float64))
    rows = [training_frame(3, i) for i in range(2)]
    for row in rows:
        row["gap"] = training_array(np.array([np.nan]))
    rows[0]["frame_mask"] = 0
    write_mixed_lmdb("gap.lmdb", [3, 3], rows)
    model = se_a_water_model()
    model["fitting_net"] = {
        "type": "property",
        "property_name": "gap",
        "neuron": [4],
    }
    training_config["model"] = normalize_model(model)
    training_config["loss"] = {"type": "property", "metric": []}
    training = training_config["training"]
    training.update(numb_steps=1, disp_freq=1)
    training["validation_data"].update(systems=["gap.lmdb"], batch_size=2)
    with (
        closing(Trainer(training_config)) as trainer,
        pytest.raises(RuntimeError, match=r"gap.lmdb\), frame 1, gap"),
    ):
        trainer.run()
    assert not list(tmp_path.glob("*.pt"))
