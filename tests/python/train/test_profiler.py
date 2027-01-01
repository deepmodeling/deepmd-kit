# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training profiler lifecycle, trace export and TensorBoard event streams."""

import json
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd.train import (
    run,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.reporting.curve import (
    DisplayInterval,
    TaskResults,
)
from deepmd.train.reporting.profiling import (
    TraceOutput,
)
from deepmd.train.workflow import (
    resolve_training,
)


def _trace_exporter(text: str = '{"traceEvents":[]}') -> Mock:
    profiler = Mock()
    profiler.export_chrome_trace.side_effect = lambda path: Path(path).write_text(text)
    return profiler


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
    profiler = _trace_exporter()
    output.write(profiler)
    assert trace.is_file() == chrome
    assert len(list(events.glob("rank0.*.pt.trace.json"))) == int(not chrome)


def test_training_trace(
    training_config: dict, monkeypatch: pytest.MonkeyPatch, tensorboard_writer: Mock
) -> None:
    """One profiler window captures complete steps for both trace formats."""
    training_config["training"].update(
        numb_steps=20,
        save_freq=1,
        profiling=True,
        profiling_file="trace.json",
        enable_profiler=True,
        tensorboard_log_dir="events",
        tensorboard=True,
        disp_freq=1,
    )
    trainer = Trainer(training_config)

    def mark_tail(
        interval: DisplayInterval, lr: float, train: TaskResults, valid: TaskResults
    ) -> None:
        with torch.profiler.record_function(f"train_tail_{interval.display_step}"):
            pass

    def mark_checkpoint(step: int) -> None:
        with torch.profiler.record_function(f"checkpoint_{step}"):
            pass

    monkeypatch.setattr(trainer, "save_checkpoint", mark_checkpoint)
    monkeypatch.setattr(trainer.tensorboard, "write", mark_tail)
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
def test_training_profiler_closes_after_failure(
    training_config: dict,
    monkeypatch: pytest.MonkeyPatch,
    blocked: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    training_config["training"].update(numb_steps=3, profiling=True)
    if blocked:
        training_config["training"]["profiling_file"] = "blocked/trace.json"
    trainer = Trainer(training_config)
    if blocked:
        # The destination becomes unavailable after the initial path check.
        Path("blocked").touch()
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
        profiler = _trace_exporter(
            json.dumps(
                {"rank": rank, "label": '{"', "traceEvents": []},
                indent=2 if rank else None,
            )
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


def test_trace_replaces_previous_trace(profile_outputs):
    import gzip

    profiler = _trace_exporter()
    profile_outputs.write(profiler)
    path = profile_outputs.profile_file
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt") as stream:
        assert json.load(stream) == {"traceEvents": []}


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


def test_profile_restart_preserves_trace_without_steps(training_config: dict) -> None:
    training_config["training"].update(
        numb_steps=1,
        save_freq=1,
        profiling=True,
        profiling_file="trace.json",
        enable_profiler=True,
        tensorboard_log_dir="events",
    )
    Trainer(training_config).run()
    trace = Path("trace.json")
    previous = trace.read_bytes()
    events = list(Path("events").glob("*.pt.trace.json"))
    assert len(events) == 1
    source = TrainingSource.load(restart_model="model.ckpt.pt")
    Trainer(*resolve_training(training_config, source)).run()
    assert trace.read_bytes() == previous == events[0].read_bytes()
    assert list(Path("events").glob("*.pt.trace.json")) == events
    training_config["training"]["numb_steps"] = 2
    source = TrainingSource.load(restart_model="model.ckpt.pt")
    Trainer(*resolve_training(training_config, source)).run()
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


@pytest.mark.parametrize(
    "partial",
    [
        "",
        '{"traceEvents": [',
        '{"traceEvents": [{\n}',
        '{"traceEvents": [1,]}',
        '{"traceEvents": {}}',
        '{"rank": 0}',
    ],
)
def test_incomplete_export_preserves_previous_trace(profile_outputs, partial):
    profiler = _trace_exporter(partial)
    with pytest.raises(OSError, match="did not write"):
        profile_outputs.write(profiler)
    assert Path(profiler.export_chrome_trace.call_args.args[0]).suffix == ".json"
    assert profile_outputs.profile_file.read_text() == "previous"
    assert not list(profile_outputs.profile_log_dir.iterdir())


@pytest.mark.parametrize("failure", ["copy", "replace", "collision", "superseded"])
def test_failed_trace_publication_preserves_outputs(
    profile_outputs: TraceOutput, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    events = profile_outputs.profile_log_dir
    events.mkdir()
    trace = profile_outputs.profile_file
    suffix = "".join(trace.suffixes)
    existing = events / f"rank0.1.pt.trace{suffix}"
    event = events / f"rank0.2.pt.trace{suffix}"
    existing.write_bytes(b"retained")
    replace = Path.replace

    def partial_copy(src: Path, dst: Path) -> None:
        dst.write_bytes(b"partial")
        raise OSError("copy interrupted")

    def fail_trace(src: Path, dst: Path) -> Path:
        if dst == trace:
            if failure == "superseded":
                other = events / "other"
                other.write_bytes(b"concurrent")
                replace(other, event)
            raise OSError("replace interrupted")
        return replace(src, dst)

    monkeypatch.setattr("time.time_ns", lambda: 1 if failure == "collision" else 2)
    if failure == "copy":
        monkeypatch.setattr("shutil.copyfile", partial_copy)
    elif failure != "collision":
        monkeypatch.setattr(Path, "replace", fail_trace)
    if failure == "collision":
        expected_error = pytest.raises(FileExistsError)
    else:
        stage = "copy" if failure == "copy" else "replace"
        expected_error = pytest.raises(OSError, match=f"{stage} interrupted")
    with expected_error:
        profile_outputs.write(_trace_exporter())
    assert trace.read_text() == "previous"
    expected = {existing}
    if failure == "superseded":
        assert event.read_bytes() == b"concurrent"
        expected.add(event)
    assert set(events.iterdir()) == expected
    assert existing.read_bytes() == b"retained"


def test_successful_training_reports_profiler_error_inside_except(
    training_config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    training_config["training"].update(numb_steps=2, profiling=True)
    profiler = Mock()
    profiler.stop.side_effect = OSError("export failed")
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    try:
        raise ValueError("handled by caller")
    except ValueError:
        with pytest.raises(OSError, match="export failed"):
            Trainer(training_config).run()


@pytest.mark.parametrize("training_fails", [False, True])
def test_training_resources_close_after_curve_error(
    training_config: dict,
    monkeypatch: pytest.MonkeyPatch,
    tensorboard_writer: Mock,
    training_fails: bool,
) -> None:
    training_config["training"].update(numb_steps=2, profiling=True, tensorboard=True)
    trainer = Trainer(training_config)
    profiler = Mock()
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    with trainer.lcurve_writer.open(Path(trainer.disp_file)) as real_curve:

        def fail_close() -> None:
            real_curve.close()
            raise OSError("curve close failed")

        curve = Mock(wraps=real_curve)
        curve.close.side_effect = fail_close
        monkeypatch.setattr(
            trainer.lcurve_writer, "open", lambda *args, **kwargs: curve
        )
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
        assert trainer.tensorboard.writer is None


def test_tensorboard_follows_learning_curve(training_config: dict) -> None:
    accumulator = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    training_config["training"].update(
        numb_steps=3,
        tensorboard=True,
        disp_avg=True,
        tensorboard_log_dir="events",
        disp_freq=3,
    )
    trainer = Trainer(training_config)
    trainer.run()
    assert trainer.tensorboard.writer is None
    log = accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in log.Scalars("train/learning_rate")] == [1, 3]
    header, _, *rows = Path("lcurve.out").read_text().splitlines()
    column = header.split()[1:].index("rmse_f_trn")
    events = log.Scalars("Default/train/rmse_f")
    assert [e.step for e in events] == [1, 3]
    assert [float(row.split()[column]) for row in rows] == pytest.approx(
        [e.value for e in events], rel=5e-3
    )
    validation_tag = next(tag for tag in log.Tags()["scalars"] if "/validation/" in tag)
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3]
    from torch.utils.tensorboard import (
        SummaryWriter,
    )

    with SummaryWriter("events") as writer:
        writer.add_scalar("train/learning_rate", -1.0, 4)
    training_config["training"]["numb_steps"] = 6
    source = TrainingSource.load(restart_model="model.ckpt.pt")
    restart = Trainer(*resolve_training(training_config, source))
    restart.run()
    log.Reload()
    rates = log.Scalars("train/learning_rate")
    assert [e.step for e in rates] == [1, 3, 4, 6]
    assert rates[2].value == -1.0
    assert "# Restart from batch 3" in Path("lcurve.out").read_text()
    assert [e.step for e in log.Tensors("train/restart/text_summary")] == [3]
    from tensorboard.backend.event_processing import (
        plugin_event_accumulator,
    )

    plugin = plugin_event_accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in plugin.Tensors("train/learning_rate")] == [1, 3, 4, 6]
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3, 6]


def test_tensorboard_close_preserves_training_error(
    training_config: dict,
    tensorboard_writer: Mock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    training_config["training"].update(numb_steps=2, tensorboard=True)
    trainer = Trainer(training_config)
    tensorboard_writer.close.side_effect = OSError("flush failed")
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
    assert trainer.tensorboard.writer is None
    assert "flush failed" in caplog.text
