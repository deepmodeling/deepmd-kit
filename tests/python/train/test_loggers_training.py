# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the training log messages."""

import datetime
import logging
import os
import pickle
import sys
from contextlib import (
    ExitStack,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import pytest

from deepmd.loggers import (
    WorkerLogConfig,
    activate_file_logging,
    is_node_main_process,
    log_destinations,
    set_log_handles,
)
from deepmd.train.reporting.curve import (
    format_training_message,
)
from deepmd.train.reporting.summary import (
    log_parameter_counts,
)

_LOGGER = "deepmd.train.reporting.summary"


def _configure_rank(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(rank % 2))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")


@pytest.mark.parametrize(
    ("rank", "local_rank", "node_visible"),
    [(0, 0, True), (1, 1, False), (2, 0, True), (2, 1, False), (2, None, False)],
)
@pytest.mark.usefixtures("isolated_logging")
def test_console_scopes_before_distributed_initialization(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rank: int,
    local_rank: int | None,
    node_visible: bool,
) -> None:
    _configure_rank(monkeypatch, rank)
    if local_rank is None:
        monkeypatch.delenv("LOCAL_RANK")
    else:
        monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    previous = os.environ.get("KMP_WARNINGS")
    set_log_handles(logging.DEBUG)
    assert os.environ.get("KMP_WARNINGS") == previous
    logger = logging.getLogger("deepmd.data.lmdb.reader")
    logger.info("Dataset summary")
    logger.info("Compile finished", extra={"rank_scope": "all"})
    logger.info("Global metric", extra={"rank_scope": "global"})
    logger.debug("Cache detail")
    logger.warning("Decoder failure")
    logger.warning("Configuration warning", extra={"rank_scope": "node"})
    logger.error(
        "Device failure",
        exc_info=RuntimeError("Worker failed"),
        extra={"rank_scope": "global"},
    )

    output = capsys.readouterr().err
    assert ("Dataset summary" in output) == node_visible
    assert ("Global metric" in output) == (rank == 0)
    assert ("Configuration warning" in output) == node_visible
    for message in (
        "Compile finished",
        "Cache detail",
        "Decoder failure",
        "Device failure",
    ):
        assert f"[rank={rank}] {message}" in output
    for message in ("Dataset summary", "Global metric", "Configuration warning"):
        for line in output.splitlines():
            if line.endswith(message):
                assert "[rank=" not in line
    assert "RuntimeError: Worker failed" in output
    assert "local=" not in output
    assert "MainProcess" not in output


@pytest.mark.usefixtures("isolated_logging")
def test_single_process_logging_keeps_its_format_and_filename(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_path = tmp_path / "train.log"
    set_log_handles(logging.INFO, log_path)
    logging.getLogger("deepmd.train").info("Single process")

    output = capsys.readouterr().err
    assert "DEEPMD INFO    Single process" in output
    assert "rank=" not in output
    assert "Single process" in log_path.read_text()
    assert list(tmp_path.iterdir()) == [log_path]
    assert is_node_main_process(0)
    assert not is_node_main_process(1)


@pytest.mark.usefixtures("isolated_logging")
def test_rank_files_retain_records_filtered_from_the_console(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    directory = tmp_path / "records"
    (directory / "child").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(directory / "child", target_is_directory=True)
    log_path = link / ".." / "train.log"
    protected = tmp_path / "train.rank2.log"
    protected.write_text("model")
    logger = logging.getLogger("deepmd.train")
    for rank in (2, 3):
        _configure_rank(monkeypatch, rank)
        set_log_handles(logging.INFO, log_path, protected_paths=[protected])
        logger.info("Rank %d dataset summary", rank)
        logger.debug("Disabled detail")
    set_log_handles(logging.INFO, log_path, protected_paths=[protected])
    assert protected.read_text() == "model"
    logger.warning("After reinitialization")

    output = capsys.readouterr().err
    assert "Rank 2 dataset summary" in output
    assert "Rank 3 dataset summary" not in output
    assert output.count("After reinitialization") == 1
    for rank in (2, 3):
        rank_path = directory / f"{log_path.stem}.rank{rank}{log_path.suffix}"
        content = rank_path.read_text()
        assert f"Rank {rank} dataset summary" in content
        assert content.count("dataset summary") == 1
        assert "Disabled detail" not in content
        assert "[rank=" not in content
        assert "MainProcess" not in content
    assert "After reinitialization" in rank_path.read_text()
    assert not log_path.exists()


@pytest.mark.usefixtures("isolated_logging")
def test_log_conflict_precedes_statistics(training_config: dict) -> None:
    from deepmd.train.loop import (
        Trainer,
    )

    cache = Path("stats.h5")
    training_config["training"]["stat_file"] = str(cache)
    with ExitStack() as startup:
        set_log_handles(logging.INFO, cache, startup=startup)
        with pytest.raises(ValueError, match="conflicts"):
            Trainer(training_config)
    assert not cache.exists()


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.usefixtures("isolated_logging")
def test_worker_inherits_the_rank_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    deferred: bool,
    request: pytest.FixtureRequest,
) -> None:
    _configure_rank(monkeypatch, 2)
    startup = ExitStack() if deferred else None
    if startup is not None:
        request.addfinalizer(startup.close)
    set_log_handles(logging.INFO, tmp_path / "train.log", startup=startup)
    # Logging integrations can keep terminal streams in their formatters.
    logger = logging.getLogger("deepmd")
    formatter = logging.Formatter("%(message)s")
    formatter.stream = sys.__stderr__
    logger.handlers[0].setFormatter(formatter)
    external_handler = logging.StreamHandler()
    external_handler.setFormatter(formatter)
    logger.addHandler(external_handler)
    # Worker logging retains its configured owner when the environment differs.
    _configure_rank(monkeypatch, 1)
    destination = tmp_path / "train.rank2.log"
    if deferred:
        assert not destination.exists()
        activate_file_logging()
    worker = pickle.loads(pickle.dumps(WorkerLogConfig.capture()))
    worker.configure()
    logging.getLogger("deepmd").info("Worker summary")
    content = destination.read_text()
    assert content.count("Worker summary") == 1
    assert "MainProcess" not in content


@pytest.mark.usefixtures("isolated_logging")
def test_node_summary_does_not_take_checkpoint_ownership(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from deepmd.train.loss import (
        EnergyLoss,
    )
    from deepmd.train.progress.storage import (
        build_checkpoint_stores,
    )
    from deepmd.train.schedule import (
        resolve_step_schedule,
    )
    from deepmd.train.tasks import (
        TrainingTask,
    )

    _configure_rank(monkeypatch, 2)
    set_log_handles(logging.INFO)
    data = SimpleNamespace(
        get_epoch_batch_counts=lambda world_size: [10], epoch_shares=(1,)
    )
    schedule = resolve_step_schedule(
        {"numb_epoch": 2},
        multi_task=False,
        tasks={"Default": TrainingTask("Default", None, EnergyLoss(1.0), data)},
        rank=2,
    )
    task_schedule = resolve_step_schedule(
        {"numb_steps": 20},
        multi_task=True,
        tasks={
            "a": TrainingTask(
                "a",
                None,
                EnergyLoss(1.0),
                SimpleNamespace(get_model_sampling_size=lambda: 1),
            ),
            "b": TrainingTask(
                "b",
                None,
                EnergyLoss(1.0),
                SimpleNamespace(get_model_sampling_size=lambda: 2),
            ),
        },
        rank=2,
    )
    checkpoint_dir = tmp_path / "checkpoints"
    store, _ = build_checkpoint_stores(
        {
            "save_dir": str(checkpoint_dir),
            "ckpt_keep_ratio": 0.5,
            "save_freq": 5,
        },
        num_steps=schedule.num_steps,
        rank=2,
    )

    output = capsys.readouterr().err
    assert "Computed num_steps=20" in output
    assert "defaulting to the native data size per task" in output
    assert "NumPy/HDF5 systems or LMDB frames" in output
    assert task_schedule.model_prob.tolist() == [1 / 3, 2 / 3]
    assert "Resolved checkpoint retention to 2" in output
    assert store.max_keep == 2
    assert not checkpoint_dir.exists()


@pytest.mark.parametrize("mpi_log", ["master", "collect", "workers"])
@pytest.mark.usefixtures("isolated_logging")
def test_explicit_mpi_logging_keeps_its_console_policy(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mpi_log: str,
    tmp_path: Path,
) -> None:
    _configure_rank(monkeypatch, 3)
    mpi = SimpleNamespace(
        COMM_WORLD=SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 1)
    )
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))
    with pytest.raises(RuntimeError, match="--mpi-log"):
        set_log_handles(logging.INFO, tmp_path / "train.log", mpi_log=mpi_log)
    assert not list(tmp_path.iterdir())
    mpi.COMM_WORLD.Get_rank = lambda: 1
    set_log_handles(logging.INFO, mpi_log=mpi_log)
    config = pickle.loads(pickle.dumps(WorkerLogConfig.capture()))
    monkeypatch.delitem(sys.modules, "mpi4py")
    config.configure()
    logging.getLogger("deepmd.train").info("MPI message")

    output = capsys.readouterr().err
    assert ("MPI message" in output) == (mpi_log != "master")
    assert "rank=3" not in output


@pytest.mark.usefixtures("isolated_logging")
def test_mpi_training_requires_matching_processes(
    monkeypatch: pytest.MonkeyPatch, training_config: dict
) -> None:
    from deepmd.train.loop import (
        Trainer,
    )

    mpi = SimpleNamespace(
        COMM_WORLD=SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 2)
    )
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))
    set_log_handles(logging.INFO, mpi_log="workers")
    with pytest.raises(RuntimeError, match="torchrun"):
        Trainer(training_config)


@pytest.mark.usefixtures("isolated_logging")
def test_collective_log_owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events = []
    handle = SimpleNamespace(
        Set_atomicity=events.append, Close=lambda: events.append("closed")
    )
    mpi = SimpleNamespace(
        COMM_WORLD=SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 1),
        File=SimpleNamespace(Open=lambda *args: handle),
        MODE_WRONLY=1,
        MODE_CREATE=2,
        MODE_APPEND=4,
    )
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))
    target = tmp_path / "shared.log"
    with ExitStack() as owner:
        set_log_handles(logging.INFO, target, mpi_log="collect", startup=owner)
        assert log_destinations() == [target]
        activate_file_logging()
        assert log_destinations() == [target]
        set_log_handles(logging.INFO)
        assert events == [True]
    assert events == [True, "closed"]


def test_progress_message_reports_wall_time_alone() -> None:
    assert (
        format_training_message(batch=100, wall_time=18.41)
        == "Batch     100: total wall time = 18.41 s"
    )


def test_progress_message_appends_the_estimated_finish() -> None:
    message = format_training_message(
        batch=100,
        wall_time=18.41,
        eta=100,
        current_time=datetime.datetime.fromisoformat("2026-06-07T05:21:29"),
    )

    assert (
        message
        == "Batch     100: total wall time = 18.41 s, eta = 0:01:40 at 2026-06-07 05:23"
    )


def test_single_task_parameter_count_is_reported_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger=_LOGGER):
        log_parameter_counts({"Default": (1_500_000, 2_000_000)}, multi_task=False)

    assert [r.message for r in caplog.records if r.name == _LOGGER] == [
        "Model Params:  2.000 M   (Trainable: 1.500 M)"
    ]


def test_multi_task_parameter_counts_explain_shared_parameters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger=_LOGGER):
        log_parameter_counts(
            {"a": (1_000_000, 1_000_000), "b": (500_000, 500_000)},
            multi_task=True,
        )

    assert [r.message for r in caplog.records if r.name == _LOGGER] == [
        "Counts are per task. Summing them can count shared parameters more than once.",
        "Model Params [a]: 1.000 M   (Trainable: 1.000 M)",
        "Model Params [b]: 0.500 M   (Trainable: 0.500 M)",
    ]
