# SPDX-License-Identifier: LGPL-3.0-or-later
"""Normalization of frame and atomic inputs across systems and tasks."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.fitting import EnergyFittingNet as ArrayFitting
from deepmd.execution.heads import (
    EnergyFittingNet,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.train.workflow import (
    get_trainer,
    resolve_training,
)

from ....cases.training.multitask import (
    _descriptor_se_e2_a,
    _generate_random_data_dir,
)


def _samples(seed: int) -> list[dict]:
    """Vary frame and atom counts independently and include a nearly constant input."""
    rng = np.random.default_rng(seed)
    return [
        {
            "fparam": rng.normal([seed, 10, 100], [2, 0.4, 1e-5], (nf, 1, 3)),
            "aparam": rng.normal([5, seed, 50], [1, 0.5, 1e-5], (nf, na, 3)),
            "find_fparam": True,
            "find_aparam": True,
        }
        for nf, na in ((5, 10), (2, 100))
    ]


def _check_statistics(
    fitting: ArrayFitting,
    name: str,
    arrays: list[np.ndarray],
    probabilities: list[float],
    protection: float = 1e-2,
) -> None:
    """Weight each observation by its task probability before taking the variance."""
    values = np.concatenate(arrays)
    weights = np.repeat(probabilities, [len(rows) for rows in arrays])
    avg = np.average(values, axis=0, weights=weights)
    std = np.sqrt(np.average((values - avg) ** 2, axis=0, weights=weights))
    np.testing.assert_almost_equal(to_numpy_array(getattr(fitting, f"{name}_avg")), avg)
    np.testing.assert_almost_equal(
        to_numpy_array(getattr(fitting, f"{name}_inv_std")),
        1 / np.maximum(std, protection),
    )


@pytest.mark.parametrize(
    "cls", [ArrayFitting, EnergyFittingNet], ids=["numpy", "torch"]
)
def test_common_input_sample(cls: type) -> None:
    """Both normalizations consume one draw and update existing buffers in place."""
    fitting = cls(2, 8, neuron=[8], numb_fparam=3, numb_aparam=3, seed=1)
    data = _samples(1)
    calls = 0

    def sample() -> list[dict]:
        nonlocal calls
        calls += 1
        return data

    buffers = {
        name: getattr(fitting, name)
        for name in ("fparam_avg", "fparam_inv_std", "aparam_avg", "aparam_inv_std")
    }
    fitting.compute_input_stats(sample)
    assert calls == 1
    for name, buffer in buffers.items():
        assert getattr(fitting, name) is buffer
    for name in ("fparam", "aparam"):
        rows = [system[name].reshape(-1, 3) for system in data]
        _check_statistics(fitting, name, rows, [1.0, 1.0])


@pytest.mark.parametrize("resume", [False, True])
def test_shared_normalization(resume: bool) -> None:
    """Restart reuses the stored values without counting a task twice."""
    options = {"neuron": [8], "numb_fparam": 3, "numb_aparam": 3}
    base = EnergyFittingNet(2, 8, **options, seed=1).to(env.DEVICE)
    link = EnergyFittingNet(2, 8, **options, seed=2).to(env.DEVICE)
    data = [_samples(1), _samples(2)[:1]]
    base.compute_input_stats(data[0])
    link.compute_input_stats(data[1])
    before = {name: value.clone() for name, value in base.named_buffers()}
    if not resume:
        wrong_width = EnergyFittingNet(2, 9, **options, seed=3).to(env.DEVICE)
        wrong_width.compute_input_stats(data[1])
        with pytest.raises(ValueError, match="dim_descrpt"):
            wrong_width.share_params(base, shared_level=0)
        torch.testing.assert_close(dict(base.named_buffers()), before, atol=0, rtol=0)
        assert set(wrong_width.nets.parameters()).isdisjoint(base.nets.parameters())

    link.share_params(base, shared_level=0, model_prob=0.6, resume=resume)
    for name, parameter in base.nets.named_parameters():
        assert link.nets.get_parameter(name) is parameter
    for name in ("fparam", "aparam"):
        assert len(base.get_param_stats()[name]) == 3
        for suffix in ("avg", "inv_std"):
            key = f"{name}_{suffix}"
            assert getattr(link, key) is getattr(base, key)
            if resume:
                torch.testing.assert_close(
                    getattr(base, key), before[key], atol=0, rtol=0
                )
        rows = [
            np.concatenate([system[name].reshape(-1, 3) for system in task])
            for task in data
        ]
        _check_statistics(base, name, rows, [1.0, 0.0 if resume else 0.6])


_FRAMES = {"default": 3, "single": 1, "water": 5}
_DEFAULT = [1.0, 0.0]
_PROTECTION = 5e-3


def _shared_config(probabilities: tuple[float, ...]) -> dict:
    return {
        "model": {
            "shared_dict": {
                "elements": ["O", "H"],
                "environment": _descriptor_se_e2_a.copy(),
                "head": {
                    "neuron": [16, 16],
                    "numb_fparam": 2,
                    "dim_case_embd": 3,
                    "default_fparam": _DEFAULT,
                    "seed": 1,
                },
            },
            "model_dict": {
                key: {
                    "type_map": "elements",
                    "descriptor": "environment",
                    "fitting_net": "head",
                    "data_stat_nbatch": 1,
                    "data_stat_protect": _PROTECTION,
                }
                for key in _FRAMES
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.5e-8,
        },
        "loss_dict": {key: {"type": "ener"} for key in _FRAMES},
        "training": {
            "model_prob": dict(zip(_FRAMES, probabilities, strict=True)),
            "data_dict": {
                key: {
                    "stat_file": f"stats/{key}",
                    "training_data": {"systems": [key], "batch_size": batch_size},
                }
                for key, batch_size in _FRAMES.items()
            },
            "numb_steps": 1,
            "seed": 10,
            "save_freq": 1,
        },
    }


@pytest.mark.parametrize("probabilities", [(0.1, 0.3, 0.6), (0.0, 0.3, 0.7)])
def test_task_statistics_and_case_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probabilities: tuple[float, ...]
) -> None:
    """Local caches retain unweighted samples, including missing inputs with defaults."""
    monkeypatch.chdir(tmp_path)
    for seed, (key, frames) in enumerate(_FRAMES.items()):
        _generate_random_data_dir(
            key, [0, 0, 1, 1, 1, 1], frames, seed, nfparam=0 if key == "default" else 2
        )
    config, links, _ = resolve_training(_shared_config(probabilities))
    trainer = get_trainer(config, shared_links=links)
    trainer.run()

    arrays = []
    heads = []
    for key, frames in _FRAMES.items():
        rows = (
            np.tile(_DEFAULT, (frames, 1))
            if key == "default"
            else np.load(Path(key) / "set.000" / "fparam.npy")
        )
        arrays.append(rows)
        expected = np.stack(
            [np.full(rows.shape[1], len(rows)), rows.sum(0), (rows**2).sum(0)], axis=1
        )
        np.testing.assert_almost_equal(np.load(f"stats/{key}/O H/fparam"), expected)
        heads.append(trainer.tasks[key].model.atomic_model.fitting_net)

    base = heads[0]
    for head in heads[1:]:
        assert head.fparam_avg is base.fparam_avg
        assert head.fparam_inv_std is base.fparam_inv_std
    _check_statistics(base, "fparam", arrays, list(probabilities), _PROTECTION)
    codes = torch.stack([head.case_embd.reshape(-1) for head in heads])
    torch.testing.assert_close(
        codes, torch.eye(3, dtype=codes.dtype, device=codes.device)
    )


def test_mismatched_case_width() -> None:
    from deepmd.config.multi_task import (
        get_case_embd_config,
    )

    branches = {
        key: {"fitting_net": {"dim_case_embd": size}}
        for key, size in (("a", 2), ("b", 3))
    }
    with pytest.raises(ValueError, match="dimension of case embedding"):
        get_case_embd_config({"model_dict": branches})
