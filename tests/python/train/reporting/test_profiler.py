# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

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
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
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


def test_trace_replaces_previous_trace(profile_outputs):
    import gzip

    profiler = _trace_exporter()
    profile_outputs.write(profiler)
    path = profile_outputs.profile_file
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt") as stream:
        assert json.load(stream) == {"traceEvents": []}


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
