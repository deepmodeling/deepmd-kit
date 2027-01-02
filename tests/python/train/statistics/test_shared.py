# SPDX-License-Identifier: LGPL-3.0-or-later
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.sources.npy import (
    _generate_random_data_dir,
)
from tests.cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)


def test_shared_statistics_use_the_pooled_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measure each branch's realized scale with its own excluded pairs."""
    from deepmd.execution.search.dense import (
        build_neighbor_graph,
    )

    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(
        {
            "type": "dpa4c",
            "channels": 8,
            "rcut": 4.0,
            "density_floor": 2.0,
            "precision": "float64",
            "seed": 11,
        }
    )
    probabilities = {"model_1": 0.25, "model_2": 0.75}
    config["training"]["model_prob"] = probabilities
    for i, (key, data) in enumerate(config["training"]["data_dict"].items()):
        path = str(tmp_path / key)
        _generate_random_data_dir(
            path, atom_types=[0, 1] * (4 + i), nframes=1, seed=12 + i
        )
        for split in ("training_data", "validation_data"):
            data[split].update(systems=[path], batch_size=1)
    config, bindings = resolve_training(config)
    config["model"]["model_dict"]["model_2"]["descriptor"]["exclude_types"] = [[0, 1]]
    with closing(Trainer(config, bindings)) as trainer:
        first, second = (task.model.get_descriptor() for task in trainer.tasks.values())
        assert first.envelope_mass is second.envelope_mass
        assert not torch.equal(first.stddev, second.stddev)

        # Each task caches its own atom count and mean before parameter sharing.
        masses, weights = [], []
        for key, probability in probabilities.items():
            directory = Path(config["training"]["data_dict"][key]["stat_file"])
            (record,) = directory.rglob("dpa4_envelope_mass_*")
            count, mass = np.load(record)
            masses.append(mass)
            weights.append(probability * count)
        assert not np.isclose(*masses)
        assert first.envelope_mass.item() == pytest.approx(
            np.average(masses, weights=weights), rel=1e-12
        )

        for task in trainer.tasks.values():
            descriptor = task.model.get_descriptor()
            (sample,) = task.sample()
            # Calibration constructs the graph in the descriptor's FP64
            # geometry precision, even when the reader supplies FP32 samples.
            coord = torch.as_tensor(
                sample["coord"], dtype=torch.float64, device=default_device()
            ).reshape(1, -1, 3)
            types = torch.as_tensor(sample["atype"], device=default_device()).reshape(
                1, -1
            )
            box = torch.as_tensor(
                sample["box"], dtype=torch.float64, device=default_device()
            ).reshape(-1, 9)
            graph = build_neighbor_graph(coord, types, box, descriptor.get_rcut())
            values = descriptor.call_graph(graph, types.flatten()).invariant
            geometry = values[:, : -descriptor.channels]
            target = (
                descriptor.type_embedding()[: descriptor.ntypes].square().mean().sqrt()
            )
            rms = geometry.square().mean(0).sqrt()
            torch.testing.assert_close(
                rms, target.expand_as(rms), atol=1e-12, rtol=1e-12
            )
            assert geometry[:, -2:].mean(0).abs().max() < 1e-12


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
    trainer = Trainer(*resolve_training(_shared_config(probabilities)))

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
            [
                np.full(rows.shape[1], len(rows)),
                rows.mean(axis=0),
                ((rows - rows.mean(axis=0)) ** 2).sum(axis=0),
            ],
            axis=1,
        )
        (record,) = (Path("stats") / key).rglob("fparam_centered_moments")
        np.testing.assert_almost_equal(np.load(record), expected)
        heads.append(trainer.tasks[key].model.atomic_model.fitting_net)

    base = heads[0]
    for head in heads[1:]:
        assert head.fparam_avg is base.fparam_avg
        assert head.fparam_inv_std is base.fparam_inv_std
    values = np.concatenate(arrays)
    weights = np.repeat(probabilities, [len(rows) for rows in arrays])
    avg = np.average(values, axis=0, weights=weights)
    std = np.sqrt(np.average((values - avg) ** 2, axis=0, weights=weights))
    np.testing.assert_almost_equal(base.fparam_avg.detach().cpu().numpy(), avg)
    np.testing.assert_almost_equal(
        base.fparam_inv_std.detach().cpu().numpy(), 1 / np.maximum(std, _PROTECTION)
    )
    codes = torch.stack([head.case_embd.reshape(-1) for head in heads])
    torch.testing.assert_close(
        codes, torch.eye(3, dtype=codes.dtype, device=codes.device)
    )
    trainer.close()


def test_shared_capacity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pool counts before collecting moments, independent of the first task."""
    from tests.cases.sources.npy import (
        write_system,
    )

    monkeypatch.chdir(tmp_path)
    for key, count, step in (("a", 3, 0.6), ("b", 7, 0.4), ("c", 3, 0.85)):
        coord = np.zeros((1, count, 3))
        coord[0, :, 0] = np.arange(count) * step
        write_system(
            Path(key),
            np.zeros(count, dtype=int),
            [{"coord": coord.reshape(1, -1), "energy": np.zeros(1)}],
        )
        Path(key, "nopbc").touch()

    def evaluate(order: str, sel: list[int] | str) -> list[torch.Tensor]:
        config = _make_multitask_config(
            {
                "type": "se_e2_r",
                "sel": sel,
                "rcut": 3.0,
                "rcut_smth": 0.5,
                "neuron": [4, 8],
                "seed": 1,
            }
        )
        model = config["model"]
        model["shared_dict"]["my_type_map"] = ["H"]
        branch = model["model_dict"]["model_1"]
        branch["fitting_net"] = {"neuron": [8, 8], "seed": 1}
        model["model_dict"] = dict.fromkeys(order, branch)
        config["loss_dict"] = {key: {"type": "ener"} for key in order}
        config["training"].update(
            model_prob=dict.fromkeys(order, 1 / len(order)),
            data_dict={
                key: {"training_data": {"systems": [key], "batch_size": 1}}
                for key in order
            },
        )
        resolved, bindings = resolve_training(config)
        with closing(Trainer(resolved, bindings)) as trainer:
            from deepmd.train.session.input import (
                resolved_input,
            )

            saved = resolved_input(resolved, bindings.shared_links)
            assert saved["model"]["shared_dict"]["my_descriptor"]["sel"] == [8]
            target = trainer.tasks["a"].model
            base = target.get_descriptor()
            for task in trainer.tasks.values():
                descriptor = task.model.get_descriptor()
                assert descriptor.get_sel() == [8]
                assert descriptor.davg is base.davg and descriptor.dstd is base.dstd
            evaluate_model = execution.bind(
                target,
                execution.Request(("energy", "force")),
                execution.Target(default_device()),
            )
            frames = AtomicFrames(
                torch.tensor(
                    [[[0.0, 0, 0], [0.6, 0, 0], [1.2, 0, 0]]],
                    dtype=torch.float64,
                    device=default_device(),
                ),
                torch.zeros((1, 3), dtype=torch.long, device=default_device()),
            )
            prediction = evaluate_model(frames)
            return [base.davg, base.dstd, prediction["energy"], prediction["force"]]

    reference = evaluate("abc", [8])
    for order in ("abc", "bac"):
        torch.testing.assert_close(evaluate(order, "auto"), reference)
