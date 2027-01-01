# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication, discovery and retention of training checkpoints."""

import hashlib
import os
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.structures import (
    AtomicFrames,
)
from deepmd.train import (
    run,
)
from deepmd.train.progress.storage import (
    CheckpointStore,
    build_checkpoint_stores,
    checkpoint_files,
    resolve_keep_ckpt_count,
)

from ....cases.training.checkpoint_guard import (
    publish_validation,
)


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(path.name)
    return path


def _assert_prefix_alias(alias: Path, target: Path, relative_target: str) -> None:
    assert alias.exists()
    if os.name == "nt":
        assert alias.read_bytes() == target.read_bytes()
        return
    assert alias.is_symlink()
    assert alias.resolve() == target
    assert alias.readlink().as_posix() == relative_target


@pytest.mark.parametrize("separate", [False, True])
def test_publish_and_locate_checkpoint(tmp_path: Path, separate: bool) -> None:
    """The restart pointer records the numbered path independently of the alias."""
    directory = tmp_path / "ckpts" if separate else tmp_path
    store = CheckpointStore(
        tmp_path / "model.ckpt",
        save_dir=directory if separate else None,
        pointer_file=tmp_path / "checkpoint",
    )
    with checkpoint_files([store], 3) as (staged,):
        staged.write_text("step 3")
    path = store.path_for(3)
    assert path == directory / "model.ckpt-3.pt"
    latest = tmp_path / "model.ckpt.pt"
    _assert_prefix_alias(latest, path, path.relative_to(tmp_path).as_posix())
    assert (tmp_path / "checkpoint").read_text() == str(path)


@pytest.mark.skipif(os.name == "nt", reason="Windows publishes a copy")
def test_checkpoint_alias_through_symlinked_directory(tmp_path: Path) -> None:
    active = tmp_path / "runs" / "active"
    active.mkdir(parents=True)
    current = tmp_path / "current"
    current.symlink_to(active, target_is_directory=True)
    store = CheckpointStore(
        current / "model.ckpt", save_dir=tmp_path / "numbered", max_keep=1
    )
    store.directory.mkdir()
    # An unrelated entry cannot become managed through its name alone.
    store.path_for(9).symlink_to("missing")
    with pytest.raises(FileExistsError), checkpoint_files([store], 9) as (path,):
        path.write_text("9")
    assert store.path_for(9).is_symlink()
    for step in (10, 20):
        with checkpoint_files([store], step) as (path,):
            path.write_text(str(step))
        assert store.alias.samefile(store.path_for(step))
        assert store.alias.read_text() == str(step)
    assert not store.path_for(10).exists()


@pytest.mark.parametrize(
    "conflict", ["checkpoint", "model.ckpt.pt", "model_ema.ckpt.pt", "model.ckpt-2.pt"]
)
def test_checkpoint_layout_preserves_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conflict: str
) -> None:
    monkeypatch.chdir(tmp_path)
    sentinel = _write(Path(conflict) / "keep.txt")
    with pytest.raises(IsADirectoryError, match=conflict):
        stores = build_checkpoint_stores({"enable_ema": True}, num_steps=2)
        with checkpoint_files(stores, 2):
            pytest.fail("A conflicting layout reached the checkpoint writer")
    assert sentinel.is_file()
    assert list(tmp_path.iterdir()) == [tmp_path / conflict]


def test_checkpoint_layout_rejects_pointer_as_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        store, _ = build_checkpoint_stores({"save_dir": "checkpoint"}, num_steps=1)
        with checkpoint_files([store], 1):
            pytest.fail("A checkpoint pointer cannot be the save directory.")
    assert not Path("checkpoint").exists()


@pytest.mark.parametrize("step", [1, 2], ids=["overwrite", "prune"])
def test_checkpoint_publication_rolls_back_both_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int
) -> None:
    monkeypatch.chdir(tmp_path)
    stores = build_checkpoint_stores(
        {"enable_ema": True, "max_ckpt_keep": 1}, num_steps=2
    )

    def save(number: int, value: str) -> None:
        with checkpoint_files(stores, number) as paths:
            for store, path in zip(stores, paths, strict=True):
                path.write_text(f"{store.prefix} {value}")

    def check(number: int, value: str) -> None:
        for store in stores:
            target = store.path_for(number)
            assert target.read_text() == f"{store.prefix} {value}"
            _assert_prefix_alias(store.alias, target.resolve(), target.name)
            assert not store.path_for(3 - number).exists()
        assert Path("checkpoint").read_text() == str(stores[0].path_for(number))

    save(1, "first")
    replace = Path.replace

    def interrupt(path: Path, target: Path) -> Path:
        if step == 1 and target == Path("checkpoint"):
            raise OSError("publication interrupted")
        if step == 2 and path == stores[1].path_for(1):
            assert not stores[0].path_for(1).exists()
            raise OSError("publication interrupted")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="publication interrupted"):
            save(step, "second")
    check(1, "first")
    save(step, "third")
    check(step, "third")


def test_prune_keeps_the_newest_checkpoints(tmp_path: Path) -> None:
    store = CheckpointStore(
        tmp_path / "model.ckpt", max_keep=2, pointer_file=tmp_path / "checkpoint"
    )
    for step in (1, 2, 10):
        with checkpoint_files([store], step) as (path,):
            path.write_text(str(step))
        assert store.alias.exists()
        assert store.path_for(1).exists() == (step <= 2)

    assert store.path_for(2).exists()


def test_run_identifies_its_own_final_checkpoint(
    training_config: dict, tmp_path: Path
) -> None:
    """A larger step from another run cannot displace this run's online weights."""
    training = training_config["training"]
    training.update(numb_steps=3, save_freq=0, save_dir="weights", max_ckpt_keep=1)
    earlier = run(training_config, launch_dir=tmp_path)
    training["numb_steps"] = 1
    result = run(training_config, launch_dir=tmp_path)
    assert result.batches_consumed == result.updates_applied == 1
    assert result.tasks == (None,)
    final = result.final_checkpoint
    assert final.path == tmp_path / "weights/model.ckpt-1.pt"
    assert final.sha256 == hashlib.sha256(final.path.read_bytes()).hexdigest()
    with final.open() as stream:
        saved = checkpoint.read(stream)
    assert saved.state["_extra_state"]["train_infos"]["step"] == 1

    data = tmp_path / "data"
    types = np.loadtxt(data / "type.raw", dtype=int)
    frames = AtomicFrames(
        positions=np.load(data / "set.000/coord.npy").reshape(-1, types.size, 3),
        atom_types=types,
        type_map=tuple((data / "type_map.raw").read_text().split()),
        pbc=True,
        cell=np.load(data / "set.000/box.npy").reshape(-1, 3, 3),
    )
    with infer.open_session(saved) as model:
        energy = model.predict(frames, outputs=("energy",))["energy"]
    with infer.open_session(earlier.final_checkpoint.path) as model:
        previous = model.predict(frames, outputs=("energy",))["energy"]
    assert np.isfinite(energy).all() and np.isfinite(previous).all()
    assert not np.array_equal(energy, previous)

    curve = tmp_path / "lcurve.out"
    before = curve.read_bytes()
    done = run(
        training_config, restart=final.path, launch_dir=tmp_path, output="unused.json"
    )
    assert not (tmp_path / "unused.json").exists()
    assert curve.read_bytes() == before
    assert done.final_checkpoint is None
    assert done.batches_consumed == done.updates_applied == 1
    curve.write_text("earlier result")
    training["stat_file"] = "cache"
    with pytest.raises(FileExistsError):
        run(training_config, launch_dir=tmp_path)
    assert curve.read_text() == "earlier result"
    assert not Path("cache").exists()
    _assert_prefix_alias(
        tmp_path / "model.ckpt.pt", final.path, "weights/model.ckpt-1.pt"
    )
    earlier.final_checkpoint.path.replace(final.path)
    with pytest.raises(ValueError, match="contents changed"), final.open():
        pytest.fail("A different checkpoint reached the reader")


@pytest.mark.parametrize("name", ["model.ckpt.pt", "checkpoint"])
def test_publication_preserves_unrelated_files(
    training_config: dict, name: str
) -> None:
    existing = Path(name)
    other = _write(Path("other-20.pt"))
    existing.write_text(other.name)
    with pytest.raises(FileExistsError, match=name):
        run(training_config)
    assert existing.read_text() == other.name
    assert not Path("lcurve.out").exists()


def test_retention_preserves_replaced_checkpoint(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=1)
    with checkpoint_files([store], 1) as (path,):
        path.write_text("1")
    other = _write(tmp_path / "other")
    other.replace(store.path_for(1))
    with checkpoint_files([store], 2) as (path,):
        path.write_text("2")
    assert store.path_for(1).read_text() == "other"
    assert store.path_for(2).read_text() == "2"


def test_prune_ignores_foreign_names_and_symlinks(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=1)
    other = _write(tmp_path / "best.ckpt-5.pt")
    unnumbered = [
        _write(tmp_path / f"model.ckpt-{number}.pt")
        for number in ("final", "02", "\uff12", "\u0662", "\u00b2")
    ]
    assert all(not store.holds(path) for path in unnumbered)
    _write(store.path_for(0))
    foreign = _write(store.path_for(4) / "keep.txt")
    link = store.path_for(900)
    if os.name != "nt":
        link.symlink_to(other)
    with checkpoint_files([store], 2) as (path,):
        path.write_text("2")
    current = store.path_for(2)

    if os.name != "nt":
        assert link.is_symlink() and link.resolve() == other
    assert other.read_text() == other.name
    assert all(path.read_text() == path.name for path in unnumbered)
    assert store.path_for(0).read_text() == store.path_for(0).name
    assert foreign.exists()
    _assert_prefix_alias(tmp_path / "model.ckpt.pt", current, "model.ckpt-2.pt")


def test_prune_without_a_window_keeps_every_checkpoint(tmp_path: Path) -> None:
    """A disabled window deletes nothing, not even higher-numbered remnants."""
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=0)
    for step in (1, 900):
        _write(store.path_for(step))

    with checkpoint_files([store], 2) as (path,):
        path.write_text("2")

    assert all(store.path_for(step).exists() for step in (1, 2, 900))


def test_retention_ratio_maps_to_a_window_count() -> None:
    assert resolve_keep_ckpt_count(None, 1000, 10) is None
    # 1000 / 10 = 100 periodic checkpoints; 40% keeps the most recent 40.
    assert resolve_keep_ckpt_count(0.4, 1000, 10) == 40
    # The final off-interval save completes exactly 100 checkpoints.
    assert resolve_keep_ckpt_count(0.07, 999, 10) == 7
    assert resolve_keep_ckpt_count(0.070001, 999, 10) == 8
    # 4 periodic checkpoints; ceil(0.4 * 4) = ceil(1.6) = 2.
    assert resolve_keep_ckpt_count(0.4, 4, 1) == 2
    # A save frequency above the run length yields a single, final checkpoint.
    assert resolve_keep_ckpt_count(0.4, 5, 100) == 1
    # The terminal checkpoint is written even if periodic saving is disabled.
    assert resolve_keep_ckpt_count(0.5, 1000, 0) == 1


def test_built_stores_share_a_directory_and_split_the_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the periodic family owns the pointer file."""
    monkeypatch.chdir(tmp_path)
    store, ema_store = build_checkpoint_stores(
        {
            "save_ckpt": "run/model.ckpt",
            "enable_ema": True,
            "save_dir": "ckpts",
            "save_freq": 2,
            "ckpt_keep_ratio": 0.5,
        },
        num_steps=8,
    )

    # 4 periodic checkpoints; ceil(0.5 * 4) = 2 for both families.
    assert (store.max_keep, ema_store.max_keep) == (2, 2)
    assert store.directory == ema_store.directory == Path("ckpts")
    assert not store.directory.exists()

    with checkpoint_files([ema_store], 1) as (staged,):
        staged.write_text("ema")
    _assert_prefix_alias(
        ema_store.alias, ema_store.path_for(1).resolve(), "../ckpts/model_ema.ckpt-1.pt"
    )
    assert not Path("run/checkpoint").exists()

    with checkpoint_files([store, ema_store], 2) as (live, ema):
        live.write_text("live")
        ema.write_text("ema")
    assert Path("run/checkpoint").read_text() == str(store.path_for(2))
    assert not Path("checkpoint").exists()


@pytest.mark.parametrize("ema_keep", [None, 2])
def test_ema_retention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ema_keep: int | None,
) -> None:
    """The EMA family inherits the regular window unless given its own."""
    monkeypatch.chdir(tmp_path)
    store, ema_store = build_checkpoint_stores(
        {"max_ckpt_keep": 7, "ema_ckpt_keep": ema_keep},
        num_steps=10,
    )
    assert store.max_keep == 7
    assert ema_store.max_keep == (7 if ema_keep is None else ema_keep)


@pytest.mark.parametrize("metric", ["e", "v"])
def test_resume_per_atom_ranking(tmp_path: Path, metric: str) -> None:
    from deepmd.config.arguments.validation import (
        ENERGY_FULL_VALIDATION_PROFILE,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
    )
    from deepmd.train.reporting.selection import (
        FullValidator,
        validation_ranking_id,
    )
    from deepmd.train.reporting.validation import (
        compute_system_metrics,
    )
    from deepmd.train.reporting.validation_log import (
        validation_report,
    )

    state = {
        "full_validation_metric": f"{metric}:mae",
        "full_validation_topk_records": [{"step": 1, "metric": 0.5}],
    }
    old = tmp_path / "best.ckpt-1.t-1.pt"
    old.write_bytes(b"original")

    def resume(
        source: str = "water", *, save_best: bool = True, criterion: str = metric
    ) -> FullValidator:
        report = validation_report(ENERGY_FULL_VALIDATION_PROFILE, f"{criterion}:mae")
        validator = FullValidator(
            report=report,
            ranking_id=validation_ranking_id(report, (source,)),
            batches=(scores,),
            compare=lambda batch: batch,
            start_step=0,
            validation_freq=1,
            save_best=save_best,
            full_val_file=tmp_path / "val.log",
            state_store=state,
            num_steps=10,
            rank=0,
            restart_training=True,
            checkpoint_dir=tmp_path,
        )
        validator.restore()
        return validator

    scores = compute_system_metrics(
        ENERGY_FULL_VALIDATION_PROFILE,
        {"energy": np.ones((2, 1)), "virial": np.full((2, 9), 2.0)},
        {
            "type": np.array([[0, -1], [0, 1]]),
            "energy": np.zeros((2, 1)),
            "virial": np.zeros((2, 9)),
            "find_energy": 1.0,
            "find_virial": 1.0,
        },
        True,
    )
    result = publish_validation(resume(), 2)
    expected = 0.75 if metric == "e" else 1.5
    assert result.selected_metric_key == f"mae_{metric}_per_atom"
    assert result.selected_metric_value == pytest.approx(expected)
    record = resume().topk_records[0]
    assert record.step == 2
    assert record.metric == pytest.approx(expected)
    first = Path(result.saved_best_path)
    first.write_bytes(b"water")
    assert not resume().topk_records
    other = resume("nio")
    assert not other.topk_records
    second = publish_validation(other, 3, "nio")
    published = resume("nio").topk_records
    assert published[0].step == 3
    # A better score with saving disabled cannot replace a published candidate.
    scores = {result.selected_metric_key: MetricTotal(0.0, 1.0, "mean")}
    paused = publish_validation(resume("nio", save_best=False), 4)
    assert paused.selected_metric_value == 0.0
    scores = {result.selected_metric_key: MetricTotal(expected * 2, 1.0, "mean")}
    resumed = resume("nio")
    assert resumed.topk_records == published
    assert publish_validation(resumed, 5).saved_best_path is None
    # Switching back to a metric cannot confer ownership of a preceding run.
    alternate = "v" if metric == "e" else "e"
    scores[f"mae_{alternate}_per_atom"] = MetricTotal(0.1, 1.0, "mean")
    for step, criterion in enumerate((alternate, metric), 6):
        saved = publish_validation(resume("nio", criterion=criterion), step)
        assert Path(saved.saved_best_path).is_file()
    assert first.read_bytes() == b"water"
    assert torch.load(second.saved_best_path, weights_only=True)["payload"] == "nio"
    assert old.read_bytes() == b"original"
