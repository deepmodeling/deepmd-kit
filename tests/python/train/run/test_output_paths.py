# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.cli.log_setup import (
    command_logging,
)
from deepmd.train import (
    run,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.sources.npy import (
    write_system,
)


@pytest.mark.usefixtures("isolated_logging")
def test_log_conflict_precedes_statistics(training_config: dict) -> None:
    from deepmd.train.session.loop import (
        Trainer,
    )

    cache = Path("stats.h5")
    training_config["training"]["stat_file"] = str(cache)
    with (
        pytest.raises(ValueError, match="conflicts"),
        command_logging(logging.INFO, cache),
    ):
        Trainer(training_config)
    assert not cache.exists()


@pytest.mark.parametrize(
    "name",
    [
        "./lcurve.out",
        "curve-link",
        "checkpoint",
        "model.ckpt.pt",
        "model.ckpt-1.pt",
        "val.log",
    ],
)
def test_trace_rejects_training_outputs(training_config: dict, name: str) -> None:
    training_config["training"].update(
        numb_steps=3, profiling=True, profiling_file=name
    )
    training_config["validating"] = {"full_validation": True, "full_val_start": 3}
    if name == "curve-link":
        try:
            Path(name).symlink_to("lcurve.out")
        except OSError:
            pytest.skip("Cannot create symbolic links")
    with pytest.raises(ValueError, match="conflicts"):
        Trainer(training_config)


def test_validation_log_protects_ranked_checkpoints(training_config: dict) -> None:
    checkpoint = Path("best_ema.ckpt-1.t-1.pt")
    checkpoint.write_bytes(b"original")
    training_config["validating"] = {
        "full_validation": True,
        "full_val_start": 0.0,
        "save_best": False,
        "full_val_file": str(checkpoint),
    }
    with pytest.raises(ValueError, match=r"best_ema\.ckpt-1\.t-1\.pt.*conflicts"):
        Trainer(training_config)
    assert checkpoint.read_bytes() == b"original"


def test_training_outputs_protect_external_checkpoint(
    tmp_path: Path, training_config: dict
) -> None:
    """The resolved input and profiler cannot overwrite source weights."""
    training_config["training"].update(numb_steps=1, save_ckpt="seed")
    Trainer(training_config).run()
    seed = tmp_path / "seed-1.pt"
    saved = seed.read_bytes()
    training_config["training"].update(numb_steps=2, save_ckpt="new.ckpt")
    checkpoint = TrainingSource.load(restart_model="seed.pt")
    with pytest.raises(ValueError, match=r"seed\.pt.*conflicts"):
        run(deepcopy(training_config), restart=checkpoint, output="seed.pt")
    assert seed.read_bytes() == saved
    Path("trace").hardlink_to(seed)
    checkpoint = TrainingSource.load(restart_model=str(seed))
    training_config["training"].update(profiling=True, profiling_file="trace")
    with pytest.raises(ValueError, match=r"trace.*conflicts"):
        Trainer(*resolve_training(training_config, checkpoint))
    assert seed.read_bytes() == saved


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
