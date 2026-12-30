# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training profiler lifecycle, trace export and TensorBoard event streams."""

import json
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd.train.prepare.finetune import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.reporting.profiling import (
    TraceOutput,
)
from deepmd.train.workflow import (
    get_trainer,
)

from ...cases.training.restart import (
    _config,
    _write_directory,
)


@pytest.fixture
def tensorboard_writer(monkeypatch):
    import sys
    from types import (
        SimpleNamespace,
    )

    writer = Mock()
    monkeypatch.setitem(
        sys.modules,
        "torch.utils.tensorboard",
        SimpleNamespace(SummaryWriter=lambda **kwargs: writer),
    )
    return writer


@pytest.mark.parametrize("chrome", [False, True])
def test_single_trace_destination(tmp_path: Path, chrome: bool) -> None:
    """An event-only profile exports directly into the event directory."""
    trace = tmp_path / "trace.json"
    events = tmp_path / "events"
    output = TraceOutput.from_config(
        {
            "profiling": chrome,
            "profiling_file": trace,
            "enable_profiler": not chrome,
            "tensorboard_log_dir": events,
        },
        rank=0,
        world_size=1,
    )
    profiler = Mock()
    profiler.export_chrome_trace.side_effect = lambda path: Path(path).write_text(
        '{"traceEvents":[]}'
    )
    output.write(profiler)
    assert trace.is_file() == chrome
    assert len(list(events.glob("rank0.*.pt.trace.json"))) == int(not chrome)


def test_training_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tensorboard_writer: Mock
) -> None:
    """One profiler window captures complete steps for both trace formats."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=20,
        save_freq=1,
        profiling=True,
        profiling_file="trace.json",
        enable_profiler=True,
        tensorboard_log_dir="events",
        tensorboard=True,
        tensorboard_freq=1,
    )
    trainer = get_trainer(config)

    def mark_tail(task_key: str, step: int, more_loss: dict, lr: float) -> None:
        with torch.profiler.record_function(f"train_tail_{step}"):
            pass

    def mark_checkpoint(step: int) -> None:
        with torch.profiler.record_function(f"checkpoint_{step}"):
            pass

    monkeypatch.setattr(trainer, "save_checkpoint", mark_checkpoint)
    monkeypatch.setattr(trainer, "_write_train_event", mark_tail)
    trainer.run()
    assert trainer.profiler is None
    trace = Path("trace.json")
    (event,) = Path("events").glob("rank0.*.pt.trace.json")
    assert trace.read_bytes() == event.read_bytes()
    data = json.loads(trace.read_bytes())["traceEvents"]
    steps = [
        e["name"]
        for e in data
        if e.get("cat") == "user_annotation"
        and e.get("name", "").startswith("ProfilerStep#")
    ]
    assert steps == [f"ProfilerStep#{i}" for i in range(16, 19)]
    markers = [
        event["name"]
        for event in data
        if event.get("cat") == "user_annotation"
        and event.get("name", "").startswith(("train_tail_", "checkpoint_"))
    ]
    assert markers == [
        f"{name}_{step}"
        for step in (17, 18, 19)
        for name in ("train_tail", "checkpoint")
    ]
    assert (
        sum(
            e.get("cat") == "user_annotation"
            and e.get("name", "").startswith("Optimizer.step#")
            for e in data
        )
        == 3
    )


@pytest.mark.parametrize("blocked", [False, True])
def test_training_profiler_closes_after_failure(tmp_path, monkeypatch, blocked, caplog):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(numb_steps=3, profiling=True)
    if blocked:
        Path("blocked").touch()
        config["training"]["profiling_file"] = "blocked/trace.json"
    trainer = get_trainer(config)
    train_step = trainer.train_step

    def fail_on_second(task, step):
        if step == 1:
            raise RuntimeError("interrupted training step")
        return train_step(task, step)

    monkeypatch.setattr(trainer, "train_step", fail_on_second)
    with pytest.raises(RuntimeError, match="interrupted training step"):
        trainer.run()
    assert trainer.profiler is None
    if blocked:
        assert "Could not close the training profiler" in caplog.text
    else:
        assert Path("timeline.json").stat().st_size > 0


@pytest.mark.parametrize("suffix", [".json", ".json.gz"])
def test_profile_outputs_are_rank_specific(tmp_path, suffix):

    outputs = []
    for rank in range(2):
        trainer = TraceOutput(
            rank=rank,
            world_size=2,
            profile_file=tmp_path / f"trace{suffix}",
            profile_log_dir=tmp_path / "events",
        )
        profiler = Mock()
        profiler.export_chrome_trace.side_effect = lambda path, rank=rank: Path(
            path
        ).write_text(
            json.dumps({"rank": rank, "label": '{"'}, indent=2 if rank else None)
        )
        trainer.write(profiler)
        outputs.append(
            (
                tmp_path / f"trace.rank{rank}{suffix}",
                next((tmp_path / "events").glob(f"rank{rank}.*.pt.trace{suffix}")),
            )
        )
    for rank, paths in enumerate(outputs):
        import gzip

        for path in paths:
            content = path.read_bytes()
            if suffix == ".json.gz":
                content = gzip.decompress(content)
            assert json.loads(content)["rank"] == rank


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
def test_trace_rejects_training_outputs(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    _write_directory(tmp_path / "data")
    config = _config(tmp_path / "data", mode="directory", multitask=False)
    config["training"].update(numb_steps=3, profiling=True, profiling_file=name)
    config["validating"] = {"full_validation": True, "full_val_start": 3}
    if name == "curve-link":
        try:
            Path(name).symlink_to("lcurve.out")
        except OSError:
            pytest.skip("Cannot create symbolic links")
    with pytest.raises(ValueError, match="profiling_file conflicts"):
        get_trainer(config)


def test_ranked_trace_rejects_config_path(tmp_path):
    output = TraceOutput(tmp_path / "out.json", None, 1, 2)
    with pytest.raises(ValueError, match="profiling_file conflicts"):
        output.check_paths(tmp_path / "input.json", tmp_path / "out.rank1.json")


def test_trace_replaces_previous_trace(profile_outputs):
    import gzip

    profiler = Mock()
    profiler.export_chrome_trace.side_effect = lambda path: Path(path).write_text(
        '{"traceEvents":[]}'
    )
    profile_outputs.write(profiler)
    path = profile_outputs.profile_file
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt") as stream:
        assert json.load(stream) == {"traceEvents": []}


def test_trace_protects_external_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All three training sources protect the same input file before profiling."""
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(numb_steps=1, save_ckpt="seed")
    get_trainer(config).run()
    seed = tmp_path / "seed-1.pt"
    saved = seed.read_bytes()
    config["training"].update(
        numb_steps=2, save_ckpt="new.ckpt", profiling=True, profiling_file="./seed-1.pt"
    )
    for source in ("init_model", "restart_model", "finetune_model"):
        checkpoint = TrainingSource.load(**{source: str(seed)})
        links = None
        if checkpoint.mode == "finetune":
            config["model"], links = get_finetune_rules(checkpoint, config["model"])
        with pytest.raises(ValueError, match="profiling_file conflicts"):
            get_trainer(config, source=checkpoint, finetune_links=links)
        assert seed.read_bytes() == saved


def test_profile_restart_preserves_trace_without_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=1,
        save_freq=1,
        profiling=True,
        profiling_file="trace.json",
        enable_profiler=True,
        tensorboard_log_dir="events",
    )
    get_trainer(config).run()
    trace = Path("trace.json")
    previous = trace.read_bytes()
    events = list(Path("events").glob("*.pt.trace.json"))
    assert len(events) == 1
    get_trainer(config, restart_model="model.ckpt.pt").run()
    assert trace.read_bytes() == previous == events[0].read_bytes()
    assert list(Path("events").glob("*.pt.trace.json")) == events
    config["training"]["numb_steps"] = 2
    get_trainer(config, restart_model="model.ckpt.pt").run()
    assert len(list(Path("events").glob("*.pt.trace.json"))) == 2
    assert trace.read_bytes() != previous


@pytest.fixture(params=[".json", ".json.gz"])
def profile_outputs(tmp_path, request):

    trace = tmp_path / f"trace{request.param}"
    trace.write_text("previous")
    events = tmp_path / "events"
    trainer = TraceOutput(
        profile_file=trace, profile_log_dir=events, world_size=1, rank=0
    )
    return trainer


@pytest.mark.parametrize("partial", ["", '{"traceEvents": [', '{"traceEvents": [{\n}'])
def test_incomplete_export_preserves_previous_trace(profile_outputs, partial):
    profiler = Mock()
    profiler.export_chrome_trace.side_effect = lambda path: Path(path).write_text(
        partial
    )
    with pytest.raises(OSError, match="did not write"):
        profile_outputs.write(profiler)
    assert Path(profiler.export_chrome_trace.call_args.args[0]).suffix == ".json"
    assert profile_outputs.profile_file.read_text() == "previous"
    assert not list(profile_outputs.profile_log_dir.iterdir())


def test_failed_event_copy_preserves_outputs(profile_outputs, monkeypatch):
    def partial_copy(src, dst):
        Path(dst).write_bytes(b"partial")
        raise OSError("copy interrupted")

    profiler = Mock()
    profiler.export_chrome_trace.side_effect = lambda path: Path(path).write_text(
        '{"traceEvents":[]}'
    )
    monkeypatch.setattr("shutil.copyfile", partial_copy)
    with pytest.raises(OSError, match="copy interrupted"):
        profile_outputs.write(profiler)
    assert profile_outputs.profile_file.read_text() == "previous"
    assert not list(profile_outputs.profile_log_dir.iterdir())


def test_successful_training_reports_profiler_error_inside_except(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(numb_steps=2, profiling=True)
    profiler = Mock()
    profiler.stop.side_effect = OSError("export failed")
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    try:
        raise ValueError("handled by caller")
    except ValueError:
        with pytest.raises(OSError, match="export failed"):
            get_trainer(config).run()


@pytest.mark.parametrize("training_fails", [False, True])
def test_training_resources_close_after_curve_error(
    tmp_path, monkeypatch, tensorboard_writer, training_fails
):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(numb_steps=2, profiling=True, tensorboard=True)
    trainer = get_trainer(config)
    profiler = Mock()
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    with trainer._open_learning_curve() as real_curve:

        def fail_close():
            real_curve.close()
            raise OSError("curve close failed")

        curve = Mock(wraps=real_curve)
        curve.close.side_effect = fail_close
        monkeypatch.setattr(trainer, "_open_learning_curve", lambda: curve)
        if training_fails:
            monkeypatch.setattr(
                trainer, "train_step", Mock(side_effect=RuntimeError("training failed"))
            )
        with pytest.raises(
            RuntimeError if training_fails else OSError,
            match="training failed" if training_fails else "curve close failed",
        ):
            trainer.run()
        assert real_curve.closed
        profiler.stop.assert_called_once()
        assert trainer.profiler is None
        tensorboard_writer.close.assert_called_once()
        assert trainer.writer is None


def test_training_tensorboard_frequency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accumulator = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3,
        tensorboard=True,
        tensorboard_freq=2,
        tensorboard_log_dir="events",
        disp_freq=3,
    )
    trainer = get_trainer(config)
    trainer.run()
    assert trainer.writer is None
    log = accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in log.Scalars("train/learning_rate")] == [1, 2]
    validation_tag = next(tag for tag in log.Tags()["scalars"] if "/validation/" in tag)
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3]
    from torch.utils.tensorboard import (
        SummaryWriter,
    )

    with SummaryWriter("events") as writer:
        writer.add_scalar("train/learning_rate", -1.0, 4)
    config["training"]["numb_steps"] = 6
    restart = get_trainer(config, restart_model="model.ckpt.pt")
    restart.run()
    log.Reload()
    rates = log.Scalars("train/learning_rate")
    assert [e.step for e in rates] == [1, 2, 4, 6]
    assert all(e.value >= 0 for e in rates)
    from tensorboard.backend.event_processing import (
        plugin_event_accumulator,
    )

    plugin = plugin_event_accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in plugin.Tensors("train/learning_rate")] == [1, 2, 4, 6]
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3, 6]


def test_tensorboard_close_preserves_training_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("tensorboard")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(numb_steps=2, tensorboard=True)
    trainer = get_trainer(config)
    writer = Mock()
    writer.close.side_effect = OSError("flush failed")
    monkeypatch.setattr("torch.utils.tensorboard.SummaryWriter", lambda **kw: writer)
    try:
        raise ValueError("handled by caller")
    except ValueError:
        with pytest.raises(OSError, match="flush failed"):
            trainer.run()
    monkeypatch.setattr(
        trainer, "train_step", Mock(side_effect=RuntimeError("training interrupted"))
    )
    with pytest.raises(RuntimeError, match="training interrupted"):
        trainer.run()
    assert trainer.writer is None
    assert "flush failed" in caplog.text
