# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gradients and validation use the same symmetric virial convention."""

from contextlib import (
    nullcontext,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest
import torch

from deepmd.train.loss.ener import (
    EnergyLoss,
)
from deepmd.train.loss.ener_spin import (
    EnergySpinLoss,
)
from deepmd.train.objective import (
    ModelWrapper,
)
from deepmd.train.reporting.selection import (
    format_metric_for_log,
    parse_validation_metric,
)
from deepmd.train.reporting.validation import (
    build_full_validators,
)
from deepmd.train.tasks import (
    TrainingTask,
)


@pytest.mark.parametrize(
    "spin, mode",
    [(False, "mse"), (False, "huber"), (True, "mae")],
)
def test_virial_projection_gradients(spin: bool, mode: str) -> None:
    parameters = {
        "starter_learning_rate": 1.0,
        "start_pref_e": 0.0,
        "limit_pref_e": 0.0,
        "start_pref_v": 1.0,
        "limit_pref_v": 1.0,
        "symm_virial": True,
        "loss_func": "mse" if mode == "huber" else mode,
    }
    if not spin:
        parameters.update(start_pref_f=0.0, limit_pref_f=0.0, use_huber=mode == "huber")
    loss = (EnergySpinLoss if spin else EnergyLoss)(**parameters)
    virial = (
        torch.arange(9, dtype=torch.float64, device="cpu")
        .reshape(1, 9)
        .requires_grad_()
    )
    labels = {"virial": torch.zeros_like(virial), "find_virial": 1.0}

    def objective(value: torch.Tensor) -> torch.Tensor:
        prediction = {
            "energy": torch.zeros((1, 1), dtype=value.dtype, device="cpu"),
            "virial": value,
        }
        return loss(1.0, 2, prediction, labels)[0]

    assert torch.autograd.gradcheck(objective, (virial,))
    (gradient,) = torch.autograd.grad(objective(virial), virial, create_graph=True)
    torch.testing.assert_close(gradient.reshape(3, 3), gradient.reshape(3, 3).T)
    antisymmetric = torch.tensor(
        [[0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=virial.dtype,
        device="cpu",
    )
    torch.testing.assert_close(objective(virial + antisymmetric), objective(virial))
    assert torch.isfinite(torch.autograd.functional.hessian(objective, virial)).all()


def test_full_validation_inherits_comparison_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = torch.nn.Module()
    model.has_spin = lambda: False
    model.get_dim_fparam = lambda: 0
    model.get_dim_aparam = lambda: 0
    labels = {
        "type": np.array([[0, 0, 1]], dtype=np.int32),
        "coord": np.zeros((1, 9)),
        "energy": np.zeros((1, 1)),
        "find_energy": 1.0,
        "atom_ener_coeff": np.array([[1.0, -1.0, np.nan]]),
        "box": np.eye(3).reshape(1, 9),
        "virial": np.zeros((1, 9)),
        "find_virial": 1.0,
    }
    data = SimpleNamespace(pbc=True, iter_test=lambda *, chunk_atoms: (labels,))
    ema = SimpleNamespace(validation_state={}, apply_shadow=lambda _: nullcontext())
    task = TrainingTask(
        "Default",
        model,
        EnergyLoss(1.0, symm_virial=True, enable_atom_ener_coeff=True),
        validation_data=data,
    )
    wrapper = ModelWrapper({task.key: task})
    wrapper.train_infos["unrelated_training_state"] = 1
    params = {
        "full_validation": True,
        "ema_full_validation": True,
        "full_val_start": 0.0,
        "validation_freq": 1,
        "save_best": False,
        "full_val_file": str(tmp_path / "val.log"),
        "validation_metric": "V:RMSE",
    }
    live, averaged = build_full_validators(
        validating_params=params,
        wrapper=wrapper,
        num_steps=2,
        rank=0,
        restart_training=True,
        checkpoint_dir=tmp_path,
        model_ema=ema,
    )
    for validator in (live, averaged):
        monkeypatch.setattr(
            validator.batches,
            "_predict_outputs",
            lambda **_: {
                "atom_energy": np.array([[1.0, -1.0, 0.0]]),
                "mask": np.array([[1, 1, 0]]),
                "virial": np.array([[0.0, 3.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
            },
        )
        result = validator.run(display_step=1, save_checkpoint=None)
        assert result.metrics["rmse_e_per_atom"] == 1.0
        assert result.metrics["rmse_v_per_atom"] == 0.0
        assert validator.state_store["full_validation_symm_virial"] is True
        content = validator.full_val_file.read_text()
        assert "symm_v=" not in content
        assert "SYMM_V_RMSE" in content
        assert "SYMM_V_MAE" in content
    task.loss = EnergyLoss(1.0)
    with pytest.raises(ValueError, match="different symm_virial"):
        build_full_validators(
            validating_params=params,
            wrapper=wrapper,
            num_steps=2,
            rank=0,
            restart_training=True,
            checkpoint_dir=tmp_path,
        )


def test_multitask_without_full_validation_has_no_default_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabling full validation leaves each task's virial convention intact."""
    from deepmd.train.workflow import (
        get_trainer,
        resolve_training,
    )

    from ....cases.training.multitask import (
        _descriptor_se_e2_a,
        _make_multitask_config,
    )

    monkeypatch.chdir(tmp_path)
    script = _make_multitask_config(_descriptor_se_e2_a)
    script["loss_dict"]["model_1"]["symm_virial"] = True
    config, links, _ = resolve_training(script)
    trainer = get_trainer(config, shared_links=links)
    try:
        assert trainer.tasks["model_1"].loss.symm_virial
        assert not trainer.tasks["model_2"].loss.symm_virial
        assert trainer.full_validator is None
        assert trainer.ema_full_validator is None
    finally:
        trainer._close_data_systems()


@pytest.mark.parametrize(
    ("family", "expected_unit"),
    [("e", "meV/atom"), ("v", "meV/atom"), ("s", "meV/Å³")],
)
def test_full_validation_symmetric_metric_labels(
    family: str, expected_unit: str
) -> None:
    from deepmd.evaluation.metrics import (
        ENERGY_FULL_VALIDATION_PROFILE,
    )

    profile = ENERGY_FULL_VALIDATION_PROFILE
    selector, metric_key = parse_validation_metric(f"{family.upper()}:RMSE", profile)
    assert selector == f"{family}:rmse"
    assert metric_key == profile.metric_key_map[selector]
    for enabled in (False, True):
        expected = (
            "SYMM_" if enabled and family in {"v", "s"} else ""
        ) + family.upper()
        columns = profile.columns(f"{family}:rmse", symm_virial=enabled)
        assert any(label == f"{expected}_RMSE" for label, _ in columns)
        label, value, unit = format_metric_for_log(
            f"{family}:rmse", 1.0, profile, symm_virial=enabled
        )
        assert label == f"{expected}:RMSE"
        assert value == 1000.0
        assert unit == expected_unit
