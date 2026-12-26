# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training profiler lifecycle and trace export."""

import json
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.train.profiling import (
    TraceOutput,
)

from .test_data_progress_restart import (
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


@pytest.mark.parametrize(
    ("chrome", "tensorboard"), [(True, False), (False, True), (True, True)]
)
def test_training_trace(tmp_path, monkeypatch, tensorboard_writer, chrome, tensorboard):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=24,
        save_freq=1,
        profiling=chrome,
        profiling_file="trace.json",
        enable_profiler=tensorboard,
        tensorboard_log_dir="events",
        tensorboard=True,
        tensorboard_freq=1,
    )
    trainer = get_trainer(config)

    def mark_tail(task_key, step, more_loss, lr):
        with torch.profiler.record_function(f"train_tail_{step}"):
            pass

    def mark_checkpoint(step):
        with torch.profiler.record_function(f"checkpoint_{step}"):
            pass

    monkeypatch.setattr(trainer, "save_checkpoint", mark_checkpoint)
    monkeypatch.setattr(trainer, "_write_train_event", mark_tail)
    trainer.run()
    assert trainer.profiler is None
    trace = Path("trace.json")
    events = list(Path("events").glob("rank0.*.pt.trace.json"))
    assert trace.exists() == chrome
    assert len(events) == int(tensorboard)
    if chrome and tensorboard:
        assert trace.read_bytes() == events[0].read_bytes()
    data = json.loads((trace if chrome else events[0]).read_bytes())["traceEvents"]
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
        "models/weights.pt",
        "models/weights_ema.pt",
        "models/.deepmd-checkpoints/weights.pt.pending",
        "models/.deepmd-checkpoints/weights_ema.pt.lock",
        "models/weights.best/.deepmd-checkpoints/trace.json",
        "custom/.deepmd-checkpoints/model.ckpt.pt.pending",
        ".deepmd-checkpoints/model.ckpt.pt.pointer.previous",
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
    if name.startswith("models/"):
        config["training"].update(
            save_dir="models", save_ckpt="weights", enable_ema=True
        )
    if name.startswith("custom/"):
        config["validating"]["save_best_dir"] = "custom"
    if name.startswith(".deepmd-checkpoints/"):
        config["training"]["save_ckpt"] = "run/model.ckpt"
    if name == "curve-link":
        try:
            Path(name).symlink_to("lcurve.out")
        except OSError:
            pytest.skip("Cannot create symbolic links")
    with pytest.raises(ValueError, match="profiling_file conflicts"):
        get_trainer(config)


@pytest.mark.parametrize("key", ["disp_file", "full_val_file"])
@pytest.mark.parametrize(
    "name",
    [
        "models/.deepmd-checkpoints/model.ckpt.pt.alias.previous",
        "models/checkpoint",
        "models/model.ckpt-1.pt",
        "model.ckpt.pt",
        "models/model.ckpt.pt",
    ],
)
def test_log_rejects_checkpoint_outputs(tmp_path, monkeypatch, key, name):
    monkeypatch.chdir(tmp_path)
    _write_directory(tmp_path / "data")
    config = _config(tmp_path / "data", mode="directory", multitask=False)
    config["training"].update(numb_steps=3, save_dir="models", profiling=False)
    config["validating"] = {"full_validation": True, "full_val_start": 3}
    section = "training" if key == "disp_file" else "validating"
    config[section][key] = name
    with pytest.raises(ValueError, match="Training log conflicts"):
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


@pytest.mark.parametrize("source", ["init_model", "restart_model", "finetune_model"])
def test_trace_protects_external_checkpoint(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(numb_steps=3, save_freq=3)
    get_trainer(config).run()
    seed = tmp_path / "seed.pt"
    saved = Path("model.ckpt.pt").read_bytes()
    seed.write_bytes(saved)
    config["training"].update(
        numb_steps=4, save_ckpt="new.ckpt", profiling=True, profiling_file="./seed.pt"
    )
    with pytest.raises(ValueError, match="profiling_file conflicts"):
        get_trainer(config, **{source: str(seed)})
    assert seed.read_bytes() == saved


def test_profile_restart_preserves_trace_without_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3,
        save_freq=3,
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
    config["training"]["numb_steps"] = 4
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
