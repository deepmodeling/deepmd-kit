# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication, discovery and retention of training checkpoints."""

import os
import platform
from pathlib import (
    Path,
)

import pytest

from deepmd.train.progress.storage import (
    CheckpointStore,
    build_checkpoint_stores,
    checkpoint_files,
    resolve_keep_ckpt_count,
)


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def _assert_prefix_alias(alias: Path, target: Path, relative_target: str) -> None:
    assert alias.exists()
    if platform.system() == "Windows":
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
    store.prepare()
    assert store.latest() == (None, 0)
    path = _write(store.path_for(3))
    assert path == directory / "model.ckpt-3.pt"
    assert store.latest() == (path, 3)
    store.publish(path)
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
    store.prepare()
    # Publication replaces the numbered entry, not its old symlink target.
    store.path_for(10).symlink_to("missing")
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
        stores = build_checkpoint_stores(
            {"enable_ema": True}, num_steps=2, ema_prefix="model_ema.ckpt"
        )
        with checkpoint_files(stores, 2):
            pytest.fail("A conflicting layout reached the checkpoint writer")
    assert sentinel.is_file()
    assert list(tmp_path.iterdir()) == [tmp_path / conflict]


def test_checkpoint_layout_rejects_pointer_as_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        build_checkpoint_stores(
            {"save_dir": "checkpoint"}, num_steps=1, ema_prefix="model_ema.ckpt"
        )
    assert not Path("checkpoint").exists()


def test_repeated_checkpoint_publication_rolls_back_both_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    stores = build_checkpoint_stores(
        {"enable_ema": True}, num_steps=1, ema_prefix="model_ema.ckpt"
    )
    if os.name != "nt":
        stores[0].alias.symlink_to("missing")

    def save(value: str) -> None:
        with checkpoint_files(stores, 1) as paths:
            for path in paths:
                path.write_text(value)

    save("first")
    replace = Path.replace

    def fail_pointer(path: Path, target: Path) -> Path:
        if target == Path("checkpoint"):
            raise OSError("pointer unavailable")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_pointer)
        with pytest.raises(OSError, match="pointer unavailable"):
            save("second")
    for store in stores:
        assert store.alias.read_text() == "first"
        assert store.path_for(1).read_text() == "first"
    assert Path("checkpoint").read_text() == str(stores[0].path_for(1))

    save("third")
    for store in stores:
        assert store.alias.read_text() == "third"
        assert store.path_for(1).read_text() == "third"


def test_prune_keeps_the_newest_checkpoints(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=2)
    for step in (1, 2, 10):
        current = _write(store.path_for(step))
        store.publish(current)
        store.prune(current)
        assert store.latest() == (current, step)
        assert store.alias.exists()
        assert store.path_for(1).exists() == (step <= 2)

    assert store.path_for(2).exists()


def test_prune_drops_checkpoints_left_by_a_longer_run(tmp_path: Path) -> None:
    """A rerun in a finished directory keeps its own checkpoint.

    Without dropping the higher-numbered remnants first, the retention window
    would discard the checkpoint that was just written and leave the run with
    no result at all.
    """
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=2)
    for step in (900, 950, 1000):
        _write(store.path_for(step))
    current = _write(store.path_for(10))

    store.prune(current)

    assert store.latest() == (current, 10)
    assert not store.path_for(900).exists()
    assert not store.path_for(950).exists()
    assert not store.path_for(1000).exists()


def test_prune_ignores_foreign_names_and_symlinks(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=1)
    other = _write(tmp_path / "best.ckpt-5.pt")
    unnumbered = _write(tmp_path / "model.ckpt-final.pt")
    foreign = _write(store.path_for(4) / "keep.txt")
    current = _write(store.path_for(2))
    store.publish(current)

    store.prune(current)

    assert other.exists()
    assert unnumbered.exists()
    assert foreign.exists()
    assert store.latest() == (current, 2)
    _assert_prefix_alias(tmp_path / "model.ckpt.pt", current, "model.ckpt-2.pt")


def test_prune_without_a_window_keeps_every_checkpoint(tmp_path: Path) -> None:
    """A disabled window deletes nothing, not even higher-numbered remnants."""
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=0)
    for step in (1, 2, 900):
        _write(store.path_for(step))

    store.prune(store.path_for(2))

    assert all(store.path_for(step).exists() for step in (1, 2, 900))


def test_prune_from_a_foreign_path_spares_the_window(tmp_path: Path) -> None:
    """A checkpoint outside the store neither dates files nor claims a slot.

    The name alone cannot decide membership: a validation checkpoint written
    elsewhere may well parse as ``<prefix>-<step>``.
    """
    store = CheckpointStore(tmp_path / "model.ckpt", max_keep=2)
    for step in (100, 200):
        _write(store.path_for(step))
    elsewhere = _write(tmp_path / "best" / "model.ckpt-150.pt")

    store.prune(elsewhere)

    assert store.path_for(100).exists()
    assert store.path_for(200).exists()
    assert elsewhere.exists()


def test_retention_ratio_maps_to_a_window_count() -> None:
    assert resolve_keep_ckpt_count(None, 1000, 10) is None
    # 1000 / 10 = 100 periodic checkpoints; 40% keeps the most recent 40.
    assert resolve_keep_ckpt_count(0.4, 1000, 10) == 40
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
        ema_prefix="run/model_ema.ckpt",
    )

    # 4 periodic checkpoints; ceil(0.5 * 4) = 2 for both families.
    assert (store.max_keep, ema_store.max_keep) == (2, 2)
    assert store.directory == ema_store.directory == Path("ckpts")
    assert store.directory.is_dir()

    ema_store.publish(_write(ema_store.path_for(1)))
    _assert_prefix_alias(
        ema_store.alias, ema_store.path_for(1).resolve(), "../ckpts/model_ema.ckpt-1.pt"
    )
    assert not Path("run/checkpoint").exists()

    store.publish(_write(store.path_for(2)))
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
        ema_prefix="model_ema.ckpt",
    )
    assert store.max_keep == 7
    assert ema_store.max_keep == (7 if ema_keep is None else ema_keep)
