# SPDX-License-Identifier: LGPL-3.0-or-later
"""Binding model inputs and labels to training tasks and losses."""

from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.batch import (
    next_training_batch,
)
from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.train.batches import (
    to_device,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.loss import (
    EnergyLoss,
    PropertyLoss,
)
from deepmd.train.tasks import (
    get_additional_data_requirement,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.models.energy import (
    energy_model_params,
)
from ...cases.training.config import (
    se_a_water_model,
)


def test_training_outputs_protect_statistics(training_config: dict) -> None:
    """Read-only statistics must already exist and survive output conflicts."""
    path = Path("stat.hdf5")
    training = training_config["training"]
    training.update(stat_file=str(path), stat_file_mode="read", numb_steps=1)
    with pytest.raises(FileNotFoundError, match="read mode"):
        Trainer(training_config)
    training["stat_file_mode"] = "update"
    Trainer(training_config).run()
    stored = path.read_bytes()
    training.update(stat_file_mode="read", disp_file=str(path))
    with pytest.raises(ValueError, match="conflicts with input"):
        Trainer(training_config)
    assert path.read_bytes() == stored


def test_statistics_cache_member_cannot_be_a_log(training_config: dict) -> None:
    cache = Path("cache")
    training = training_config["training"]
    training.update(stat_file=str(cache), disp_file="cache/O H/bias_atom_energy")
    with pytest.raises(ValueError, match="conflicts with input"):
        Trainer(training_config)
    assert not cache.exists()
    cache.mkdir()
    member = cache / "stats.npy"
    member.write_bytes(b"statistics")
    curve = Path("lcurve.out")
    curve.hardlink_to(member)
    training.update(disp_file=str(curve), stat_file_mode="read")
    with pytest.raises(ValueError, match="conflicts with input"):
        Trainer(training_config)
    assert member.read_bytes() == b"statistics"


@pytest.mark.parametrize("name", ["type", "pair_margin", "hessian", "label:type"])
def test_property_training_observations(tmp_path: Path, name: str) -> None:
    """Statistics and supervision read the same literal property beside the geometry."""
    target = np.array([[2.5, -0.5]])
    frame = {
        "coord": np.array([[0.0, 0, 0, 1, 0, 0]]),
        "box": np.eye(3).reshape(1, 9) * 8,
        name: target,
    }
    system = write_system(tmp_path / "data", np.array([0, 1]), [frame])
    data = DeepmdDataSystem([system], 1)
    data.add_data_requirements(PropertyLoss(2, name).label_requirement)
    np.testing.assert_array_equal(make_stat_input(data, 1)[0][name], target)
    inputs, labels = to_device(next_training_batch(data))
    np.testing.assert_array_equal(inputs["atype"].cpu(), [[0, 1]])
    np.testing.assert_array_equal(labels[name].cpu(), target)


def test_polar_training_observations(training_config: dict) -> None:
    """Training consumes the declared atom and frame matrices in channel order."""
    model = se_a_water_model()
    model["fitting_net"]["type"] = "polar"
    training_config["model"] = model
    training_config["loss"] = {"type": "tensor", "pref_atomic": 1, "pref": 1}
    sites = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    total = sites.sum(axis=0)
    for directory in Path("data").glob("set.*"):
        np.save(directory / "atomic_polarizability.npy", [sites, sites])
        np.save(directory / "polarizability.npy", [total, total])
    with closing(Trainer(*resolve_training(training_config))) as trainer:
        (task,) = trainer.tasks.values()
        _, labels = to_device(next_training_batch(task.training_data))
    np.testing.assert_array_equal(
        labels["atom_polarizability"].cpu(), sites.reshape(1, -1)
    )
    np.testing.assert_array_equal(labels["polarizability"].cpu(), total.reshape(1, -1))


def test_checkpoint_directory_preserves_input_sets(training_config: dict) -> None:
    """A future set enters the reader's search as soon as it is created."""
    training = training_config["training"]
    system = Path(training["training_data"]["systems"][0])
    directory = system / "set.002"
    for path in (directory, directory / ".." / "checkpoints"):
        training["save_dir"] = str(path)
        with pytest.raises(ValueError, match="conflicts with input"):
            Trainer(training_config)
        assert not directory.exists()

    label = system / "set.001" / "energy.npy"
    alias = Path("labels")
    alias.hardlink_to(label)
    training.update(save_dir="work", disp_file="work/../labels")
    with pytest.raises(ValueError, match="conflicts with input"):
        Trainer(training_config)
    assert not Path("work").exists()


@pytest.mark.parametrize("split", ["training_data", "validation_data"])
def test_filtered_system_remains_an_input(training_config: dict, split: str) -> None:
    """The atom budget limits the sample without granting write access."""
    system = Path("large")
    write_system(
        system,
        np.array([0, 1, 1, 1]),
        [{"coord": np.arange(12).reshape(1, 12), "box": np.eye(3).reshape(1, 9)}],
    )
    training = training_config["training"]
    training[split]["systems"].append(str(system))
    training[split]["batch_size"] = "filter:3"
    curve = Path("lcurve.out")
    curve.hardlink_to(system / "type.raw")
    training["disp_file"] = str(curve)
    with pytest.raises(ValueError, match="conflicts with input"):
        Trainer(training_config)


def test_input_link_protects_an_intermediate_checkpoint(training_config: dict) -> None:
    """Replacing a named link must not redirect a force column."""
    training = training_config["training"]
    system = Path(training["training_data"]["systems"][0])
    force = system / "set.000" / "force.npy"
    original = force.rename(system / "forces")
    checkpoint = Path("net-1.pt").absolute()
    checkpoint.symlink_to(original)
    force.symlink_to(checkpoint)
    training.update(numb_steps=2, save_freq=1, save_ckpt="net")
    with pytest.raises(ValueError, match="conflicts with a checkpoint"):
        Trainer(training_config)
    assert force.samefile(original)


def test_property_cannot_replace_a_model_input(training_config: dict) -> None:
    """The data reader routes fparam to inputs even for an unconditional model."""
    training_config["model"]["fitting_net"] = {
        "type": "property",
        "property_name": "fparam",
        "neuron": [4],
    }
    training_config["loss"] = {"type": "property"}
    with pytest.raises(ValueError, match="label 'fparam' conflicts"):
        Trainer(*resolve_training(training_config))


@pytest.mark.parametrize("default", [None, [0.0, 1.0]])
def test_fparam_data_requirement(default: list[float] | None) -> None:
    """Frame parameters are mandatory unless the fitting supplies a default."""
    params = energy_model_params()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=0, default_fparam=default)
    (field,) = get_additional_data_requirement(build(params))
    assert field.key == "fparam"
    assert field.ndof == 2
    assert field.must is (default is None)
    if default is None:
        assert field.source_policy == "tracked"
        assert field.default == 0.0
    else:
        assert field.source_policy == "default"
        np.testing.assert_array_equal(field.default, default)


@pytest.mark.parametrize("force_set", [0, 1])
def test_mixed_set_statistics_and_force_gradient(
    tmp_path: Path, force_set: int
) -> None:
    """Each label contributes exactly once regardless of which set is read first."""
    energy = 100000.001
    sets = [
        {"coord": np.array([[1.0, 0.0, 0.0]]), "force": np.full((1, 3), 3.0)},
        {"coord": np.array([[4.0, 0.0, 0.0]]), "energy": np.array([[energy]])},
    ]
    if force_set:
        sets.reverse()
    (tmp_path / "nopbc").touch()
    system = write_system(tmp_path, np.array([0]), sets)
    loss = EnergyLoss(starter_learning_rate=1.0, start_pref_e=1.0, start_pref_f=1.0)
    data = DeepmdDataSystem([system], "mixed:2")
    data.add_data_requirements(loss.label_requirement)
    with preserve_training_data_progress({"statistics": data}):
        samples = make_stat_input(data, nbatches=2)
        bias, _ = compute_output_stats(samples, 1, "energy")
    np.testing.assert_allclose(bias["energy"], [[energy]])

    inputs, labels = to_device(next_training_batch(data))
    assert labels["energy"].max().item() == energy
    coord = inputs["coord"]
    weight = coord.new_tensor(1.0, requires_grad=True)
    model = {
        "energy": torch.full_like(labels["energy"], energy),
        "force": (coord[:, :1] * weight).expand(-1, 3),
        "mask": inputs["atype"] >= 0,
    }
    value, metrics = loss(1.0, 1, model, labels)
    value.backward()
    # Only x = 1 carries force labels. The objective is (w - 3)^2.
    assert value.item() == 4.0
    assert metrics["rmse_f"].item() == 2.0
    assert weight.grad.item() == -4.0


@pytest.mark.parametrize("cache", ["stats", "stats.h5"])
def test_statistics_cache_sample_identity(
    tmp_path: Path, training_config: dict, cache: str
) -> None:
    """Cache lookup honors both the batch budget and row multiplicities."""
    system = write_system(
        tmp_path / "hydrogen",
        np.array([1]),
        [{"coord": np.zeros((2, 3)), "energy": np.array([2.0, 8.0])}],
        type_map=["O", "H"],
    )
    (Path(system) / "nopbc").touch()
    training_config["model"] = se_a_water_model()
    training_config["loss"] = {"type": "ener", "start_pref_f": 0, "limit_pref_f": 0}
    training = training_config["training"]
    training.pop("validation_data", None)
    training.update(
        stat_file=cache, training_data={"systems": [system], "batch_size": 1}
    )

    def bias(budget: int, mode: str) -> float:
        training_config["model"]["data_stat_nbatch"] = budget
        training["stat_file_mode"] = mode
        args = resolve_training(training_config)
        with closing(Trainer(*args, compute_neighbor_stats=False)) as trainer:
            model = trainer.tasks["Default"].model
            return float(model.get_out_bias().flatten()[1])

    assert bias(1, "update") == pytest.approx(2.0)
    assert bias(1, "read") == pytest.approx(2.0)
    with pytest.raises(ValueError, match="sample"):
        bias(2, "read")
    assert bias(2, "update") == pytest.approx(5.0)
    np.save(Path(system) / "set.000" / "numb_copy.npy", [0, 1])
    with pytest.raises(ValueError, match="sample"):
        bias(1, "read")
    assert bias(1, "update") == pytest.approx(8.0)
