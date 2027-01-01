# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin data requirements and magnetic-force supervision."""

import copy
import math
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    NativeSpinEnergyModel,
)
from deepmd.train import (
    run,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.native_spin import (
    NATIVE_SPIN_CONFIG,
)
from tests.cases.training.config import (
    native_spin_training_config,
)


@pytest.mark.parametrize("allow_missing", [True, False])
def test_spin_data_requirement(allow_missing: bool) -> None:
    """Index and symbol selections reach both the descriptor and the input reader."""
    from deepmd.train.session.tasks import (
        get_additional_data_requirement,
    )

    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["use_spin"] = [0] if allow_missing else ["Ni"]
    if allow_missing:
        config["spin"]["allow_missing_label"] = True
    model = build(config)
    assert model.spin.use_spin.tolist() == [True, False]
    assert list(model.atomic_model.descriptor.use_spin) == [True, False]
    reqs = get_additional_data_requirement(model, config)
    spin_req = next(rr for rr in reqs if rr.key == "spin")
    assert spin_req.must is not allow_missing
    assert spin_req.default == 0.0
    assert spin_req.source_policy == ("default" if allow_missing else "tracked")


@pytest.mark.parametrize(
    ("conditioned", "magnetic_only"), [(False, False), (True, False), (False, True)]
)
def test_magnetic_force_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    conditioned: bool,
    magnetic_only: bool,
) -> None:
    """Magnetic-force supervision alone must update spin-embedding weights."""
    monkeypatch.chdir(tmp_path)
    config = native_spin_training_config()
    if conditioned:
        config["model"]["descriptor"].update(
            add_chg_spin_ebd=True, default_chg_spin=[0.0, 2.0]
        )
    if magnetic_only:
        config["loss"].update(
            start_pref_e=0.0,
            limit_pref_e=0.0,
            start_pref_fr=0.0,
            limit_pref_fr=0.0,
            start_pref_fm=1.0,
            limit_pref_fm=1.0,
        )
    config = resolve_training(config)[0]
    with closing(Trainer(config)) as trainer:
        task = trainer.tasks[DEFAULT_TASK_KEY]
        model = task.model
        assert isinstance(model, NativeSpinEnergyModel)
        assert model.has_chg_spin_ebd() is conditioned
        weights = {
            p: p.detach().clone()
            for name, p in model.named_parameters()
            if "spin_embedding" in name
        }
        for step in range(2):
            result = trainer.train_step(task, step)
            assert result.step_applied
            metrics = result.display_metrics()
            for key in ("rmse", "rmse_fm"):
                assert torch.isfinite(metrics[key]) and metrics[key] > 0
            if magnetic_only:
                assert "rmse_e" not in metrics and "rmse_fr" not in metrics
        assert any(p.grad is not None and p.grad.count_nonzero() for p in weights)
        assert any(not torch.equal(p, initial) for p, initial in weights.items())


def test_nonmagnetic_batch_reports_no_magnetic_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Magnetic labels without magnetic sites do not represent an exact fit."""
    monkeypatch.chdir(tmp_path)
    config = native_spin_training_config(1)
    config["model"]["spin"]["use_spin"] = [False, False]
    run(config)
    lines = (tmp_path / "lcurve.out").read_text().splitlines()
    row = dict(zip(lines[0].split()[1:], map(float, lines[-1].split()), strict=True))
    for phase in ("trn", "val"):
        assert math.isnan(row[f"rmse_fm_{phase}"])
        assert math.isfinite(row[f"rmse_fr_{phase}"])
