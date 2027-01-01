# SPDX-License-Identifier: LGPL-3.0-or-later
"""On-disk layout and retention policy of periodic training checkpoints.

A run writes one numbered file per checkpoint and keeps a fixed-size window of
the most recent ones.  Both the naming and the pruning are pure filesystem
concerns, independent of how a backend serializes its state, so they are
described once here and shared by every backend.
"""

from __future__ import (
    annotations,
)

import json
import logging
import os
import re
import shutil
import stat
from contextlib import (
    ExitStack,
    contextmanager,
    nullcontext,
)
from dataclasses import (
    dataclass,
)
from math import (
    ceil,
)
from pathlib import (
    Path,
)
from tempfile import (
    mkdtemp,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.loggers import (
    is_node_main_process,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Sequence,
    )

log = logging.getLogger(__name__)

__all__ = [
    "CheckpointStore",
    "build_checkpoint_stores",
    "checkpoint_files",
    "publish_checkpoint",
    "resolve_keep_ckpt_count",
]


def _entry_path(path: Path) -> Path:
    """Resolve the containing directory without following the entry being replaced."""
    return path.parent.resolve() / path.name


class CheckpointStore:
    """Naming, publication and retention of a family of checkpoints.

    Numbered checkpoints are written as ``<directory>/<name>-<step><suffix>``,
    where ``<name>`` is the file name of ``prefix`` and ``<directory>`` is
    ``save_dir`` when given and the directory of ``prefix`` otherwise.
    Publishing a checkpoint points the prefix-named files at it, so a consumer
    that only knows the prefix always reaches the newest checkpoint.

    Parameters
    ----------
    prefix : str or Path
        The checkpoint prefix, such as ``model.ckpt``. Its directory receives
        the prefix-named symlinks, and its file name seeds the numbered files.
    save_dir : Path, optional
        Directory holding the numbered checkpoints. Defaults to the directory
        of ``prefix``.
    max_keep : int, optional
        Number of most recent numbered checkpoints to retain. Values below one
        retain every checkpoint.
    suffix : str, optional
        File suffix of a checkpoint, including the leading dot.
    pointer_file : str or Path, optional
        File recording the path of the most recently published checkpoint.
        ``None`` publishes symlinks only, which is what a secondary family of
        checkpoints, such as the EMA one, requires so that it does not claim
        the pointer of the primary family.
    """

    def __init__(
        self,
        prefix: str | Path,
        *,
        save_dir: Path | None = None,
        max_keep: int = 5,
        suffix: str = ".pt",
        pointer_file: str | Path | None = None,
    ) -> None:
        self.prefix = Path(prefix)
        self.directory = Path(save_dir) if save_dir is not None else self.prefix.parent
        self.max_keep = int(max_keep)
        self.suffix = suffix
        self.pointer_file = Path(pointer_file) if pointer_file is not None else None

    @property
    def alias(self) -> Path:
        """Return the stable name of this checkpoint family."""
        return self.prefix.with_name(self.prefix.name + self.suffix)

    def prepare(self) -> None:
        """Check the layout before creating any checkpoint directory."""
        _prepare_stores([self])

    def path_for(self, step: int) -> Path:
        """Return the path of the checkpoint recorded at a step.

        Parameters
        ----------
        step : int
            Training step encoded into the file name.

        Returns
        -------
        Path
            Path of the numbered checkpoint of this store.
        """
        return self.directory / f"{self.prefix.name}-{step}{self.suffix}"

    def step_of(self, path: Path) -> int | None:
        """Return the step encoded in a checkpoint name, or ``None``.

        Only the file name is inspected; see :meth:`holds` for membership of
        this store.

        Parameters
        ----------
        path : Path
            Candidate checkpoint path.

        Returns
        -------
        int or None
            The step of a numbered checkpoint of this store, or ``None`` when
            the name does not follow ``<name>-<step><suffix>``.
        """
        stem_prefix = f"{self.prefix.name}-"
        if path.suffix != self.suffix or not path.name.startswith(stem_prefix):
            return None
        step_text = path.name[len(stem_prefix) : -len(self.suffix)]
        if not step_text.isdigit():
            return None
        return int(step_text)

    def holds(self, path: Path) -> bool:
        """Whether a path is a numbered checkpoint of this store.

        Parameters
        ----------
        path : Path
            Candidate checkpoint path.

        Returns
        -------
        bool
            ``True`` when the path lies in this store's directory and its name
            encodes a step.
        """
        return (
            self.step_of(path) is not None
            and path.parent.resolve() == self.directory.resolve()
        )

    def publish(self, path: Path) -> None:
        """Point the prefix-named files and the pointer file at a checkpoint.

        Parameters
        ----------
        path : Path
            Checkpoint the prefix-named files resolve to from now on.
        """
        _check_layout([self])
        with _checkpoint_transaction() as transaction:
            self._stage_aliases(transaction, path, path)
            transaction.publish()

    def _stage_aliases(
        self, transaction: _CheckpointTransaction, path: Path, source: Path
    ) -> None:
        """Stage the stable name and the backend's restart pointer."""
        alias = self.alias
        pending = transaction.stage(alias)
        if os.name != "nt":
            pending.symlink_to(
                os.path.relpath(_entry_path(path), alias.parent.resolve())
            )
        elif self.suffix in _DIRECTORY_CHECKPOINTS:
            shutil.copytree(source, pending)
        else:
            shutil.copyfile(source, pending)
        if self.pointer_file is not None:
            pointer = transaction.stage(self.pointer_file)
            pointer.write_text(alias.name if self.suffix == ".jax" else str(path))

    def prune(self, current: Path) -> None:
        """Drop the checkpoints made obsolete by a fresh one.

        Checkpoints numbered above the current step are remnants of a longer
        earlier run over the same directory. They are removed first: leaving
        them in place would let the retention window discard the freshly
        written checkpoint instead, so a rerun in a finished directory would
        keep no result at all. The window then retains the newest ``max_keep``
        checkpoints. The checkpoint just written is never removed.

        Parameters
        ----------
        current : Path
            Path of the checkpoint that was just written. A path this store
            does not hold, such as a checkpoint selected by validation, dates
            nothing and claims no slot of the window.
        """
        with _checkpoint_transaction() as transaction:
            self._prune(current, transaction)

    def _prune(self, current: Path, transaction: _CheckpointTransaction) -> None:
        if self.max_keep < 1:
            return
        current_step = self.step_of(current) if self.holds(current) else None
        retained: list[tuple[int, Path]] = []
        for path in self.directory.glob(f"*{self.suffix}"):
            step = self.step_of(path)
            if step is None or not _is_checkpoint(path):
                continue
            if current_step is not None and path.name == current.name:
                continue
            if current_step is not None and step > current_step:
                transaction.remove(path)
            else:
                retained.append((step, path))
        retained.sort(key=lambda item: (item[0], item[1].name))
        # The current checkpoint occupies one slot of the window when this
        # store holds it.
        occupied = 1 if current_step is not None else 0
        excess = max(0, len(retained) + occupied - self.max_keep)
        for _, path in retained[:excess]:
            transaction.remove(path)


def _mode(path: Path) -> int:
    """Inspect the directory entry itself, including a dangling symlink."""
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return 0


def _is_orbax_checkpoint(path: Path) -> bool:
    # All live, EMA and merged JAX models contain these two Orbax items.
    # Check each component separately so no symlink supplies their identity.
    return (
        stat.S_ISDIR(_mode(path / "state"))
        and stat.S_ISREG(_mode(path / "state" / "_METADATA"))
        and stat.S_ISDIR(_mode(path / "model_def_script"))
        and stat.S_ISREG(_mode(path / "model_def_script" / "metadata"))
    )


def _is_tf2_checkpoint(path: Path) -> bool:
    """Identify a single DeePMD CheckpointManager save without loading TF."""
    files = {entry.name for entry in path.iterdir()}
    metadata = {"checkpoint", "training_state.json"}
    if not metadata <= files or any(
        not stat.S_ISREG(_mode(path / name)) for name in files
    ):
        return False

    # Re-ranking renames the directory but keeps the manager's relative prefix.
    try:
        pointer = (path / "checkpoint").read_text().partition("\n")[0]
        state = json.loads((path / "training_state.json").read_text())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    match = re.fullmatch(r'model_checkpoint_path: "([^"/\\]+)"', pointer)
    if (
        match is None
        or not isinstance(state, dict)
        or state.get("backend") != "TensorFlow2"
        or not isinstance(state.get("model_def_script"), dict)
    ):
        return False
    prefix = match.group(1)
    # Only a complete set of shards belongs to this save. Extra entries may
    # contain unrelated user data and prevent replacement or pruning.
    expected = metadata | {f"{prefix}.index"}
    shards = len(files) - len(expected)
    expected.update(
        f"{prefix}.data-{index:05d}-of-{shards:05d}" for index in range(shards)
    )
    return shards > 0 and files == expected


_DIRECTORY_CHECKPOINTS = {".jax": _is_orbax_checkpoint, ".tf2": _is_tf2_checkpoint}


def _is_checkpoint(path: Path) -> bool:
    """Require the checkpoint type and directory layout declared by the suffix."""
    mode = _mode(path)
    recognize = _DIRECTORY_CHECKPOINTS.get(path.suffix)
    if recognize is None:
        return stat.S_ISREG(mode)
    return stat.S_ISDIR(mode) and recognize(path)


def _check_destination(path: Path, *, directory: bool) -> int:
    """Return the entry mode if publishing the requested type is safe."""
    mode = _mode(path)
    if not mode or stat.S_ISLNK(mode):
        return mode
    if directory and stat.S_ISDIR(mode) and _is_checkpoint(path):
        return mode
    if not directory and stat.S_ISREG(mode):
        return mode
    if stat.S_ISDIR(mode):
        raise IsADirectoryError(
            f"Refusing to replace directory {path} with a checkpoint"
        )
    raise FileExistsError(f"Incompatible checkpoint destination: {path}")


def _check_layout(
    stores: Sequence[CheckpointStore], step: int | None = None
) -> set[Path]:
    """Return the required directories after reserving every output name."""
    outputs: list[tuple[Path, bool]] = []
    for store in stores:
        if store.pointer_file is not None:
            outputs.append((store.pointer_file, False))
        directory = store.suffix in _DIRECTORY_CHECKPOINTS
        outputs.append((store.alias, os.name == "nt" and directory))
        if step is not None:
            outputs.append((store.path_for(step), directory))

    # Resolve parents only. Resolving an alias itself would conflate a valid
    # existing symlink with the numbered checkpoint it points to.
    reserved: set[Path] = set()
    for path, _ in outputs:
        entry = _entry_path(path)
        if entry in reserved:
            raise ValueError(f"Duplicate checkpoint output: {path}")
        reserved.add(entry)
    folders = {s.directory for s in stores} | {s.prefix.parent for s in stores}
    # A prefix inside a numbered checkpoint would be lost when it is pruned.
    for folder in folders:
        for parent in (folder, *folder.parents):
            if _entry_path(parent) in reserved or any(
                store.holds(parent) for store in stores
            ):
                raise ValueError(
                    f"Checkpoint directory {folder} conflicts with output {parent}"
                )
    for path, directory in outputs:
        _check_destination(path, directory=directory)
    return folders


def _prepare_stores(stores: Sequence[CheckpointStore]) -> None:
    for folder in _check_layout(stores):
        folder.mkdir(parents=True, exist_ok=True)


@dataclass
class _CheckpointTransaction:
    """Keep every displaced entry recoverable until the entire save succeeds."""

    workspace: ExitStack
    rollback: ExitStack
    pending: list[tuple[Path, Path]]

    def _temporary(self, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        directory = mkdtemp(dir=target.parent, prefix=".checkpoint-")
        self.workspace.callback(shutil.rmtree, directory)
        return Path(directory) / target.name

    def stage(self, target: Path) -> Path:
        source = self._temporary(target)
        self.pending.append((source, target))
        return source

    def publish(self) -> None:
        for source, target in self.pending:
            publish_checkpoint(source, target, transaction=self)

    def move(self, source: Path, target: Path) -> None:
        source.replace(target)
        self.rollback.callback(target.rename, source)

    def remove(self, path: Path) -> None:
        """Keep displaced checkpoints recoverable until publication succeeds."""
        previous = self._temporary(path)
        self.move(path, previous)
        if not previous.is_symlink() and not _is_checkpoint(previous):
            raise FileExistsError(f"Refusing to remove unrecognized checkpoint {path}")


@contextmanager
def _checkpoint_transaction() -> Iterator[_CheckpointTransaction]:
    workspace = ExitStack()
    rollback = ExitStack()
    try:
        yield _CheckpointTransaction(workspace, rollback, [])
        rollback.pop_all()
    finally:
        # If the filesystem also rejects restoration, retain the displaced
        # checkpoints in their staging directories for recovery.
        rollback.close()
        workspace.close()


@contextmanager
def checkpoint_files(
    stores: Sequence[CheckpointStore], step: int
) -> Iterator[list[Path]]:
    """Publish live and EMA checkpoints, stable names and retention together."""
    _check_layout(stores, step)
    paths = [store.path_for(step) for store in stores]
    with _checkpoint_transaction() as transaction:
        staged = [transaction.stage(path) for path in paths]
        yield staged
        # The first family owns the restart pointer, published last.
        for index in reversed(range(len(stores))):
            stores[index]._stage_aliases(transaction, paths[index], staged[index])
        transaction.publish()
        for store, path in zip(stores, paths, strict=True):
            store._prune(path, transaction)


def publish_checkpoint(
    staged: Path,
    destination: Path,
    *,
    transaction: _CheckpointTransaction | None = None,
) -> None:
    """Publish a complete checkpoint alone or as part of a larger save."""
    mode = staged.lstat().st_mode
    if not stat.S_ISLNK(mode) and not _is_checkpoint(staged):
        raise ValueError(f"Unrecognized staged checkpoint: {staged}")
    directory = stat.S_ISDIR(mode)
    existing = _check_destination(destination, directory=directory)
    scope = (
        _checkpoint_transaction() if transaction is None else nullcontext(transaction)
    )
    with scope as updates:
        if existing and directory:
            # A directory cannot replace a non-empty directory or a symlink.
            updates.remove(destination)
        if existing and not directory:
            # Keep the old inode for rollback without a gap in the public name.
            # A symlink is backed up as a link, never its target.
            previous = updates._temporary(destination)
            os.link(destination, previous, follow_symlinks=False)
            staged.replace(destination)
            updates.rollback.callback(previous.replace, destination)
        else:
            updates.move(staged, destination)


def resolve_keep_ckpt_count(
    ckpt_keep_ratio: float | None, num_steps: int, save_freq: int
) -> int | None:
    """Convert a checkpoint-retention ratio into a sliding-window keep count.

    A checkpoint is written every ``save_freq`` steps and once more at the
    final step, so a run of ``num_steps`` produces ``ceil(num_steps /
    save_freq)`` of them in total (the terminal checkpoint is off-cadence when
    ``num_steps`` is not a multiple of ``save_freq``). Keeping the most recent
    ``ceil(ratio * total)`` is equivalent to retaining the final ``ratio``
    fraction of the run by step, without the caller computing the count by
    hand.

    Parameters
    ----------
    ckpt_keep_ratio : float or None
        The fraction of the training run, by step, whose periodic checkpoints
        are retained. ``None`` leaves the keep count unchanged.
    num_steps : int
        The total number of training steps, already resolved (including when
        derived from ``numb_epoch``).
    save_freq : int
        The checkpoint saving frequency in steps. Values below one disable
        periodic saving, leaving the final checkpoint as the only one.

    Returns
    -------
    int or None
        The number of most recent checkpoints to keep (at least one), or
        ``None`` when ``ckpt_keep_ratio`` is not set.
    """
    if ckpt_keep_ratio is None:
        return None
    total_ckpts = max(1, ceil(num_steps / save_freq)) if save_freq > 0 else 1
    return max(1, ceil(ckpt_keep_ratio * total_ckpts))


def build_checkpoint_stores(
    training_params: Mapping[str, Any],
    *,
    num_steps: int,
    ema_prefix: str | Path,
    rank: int = 0,
    suffix: str = ".pt",
    run_on_chief: Callable[..., None] | None = None,
) -> tuple[CheckpointStore, CheckpointStore]:
    """Build the checkpoint stores of a training run.

    A run keeps two families of checkpoints: the periodic ones, which carry
    the live weights and the state needed to resume, and the EMA ones, which
    carry smoothed weights only. They share a directory and differ in prefix,
    retention and whether they own the pointer file.

    Parameters
    ----------
    training_params : Mapping[str, Any]
        The normalized ``training`` section. ``save_ckpt``, ``save_dir``,
        ``save_freq``, ``max_ckpt_keep``, ``ckpt_keep_ratio`` and
        ``ema_ckpt_keep`` are read from it. When ``ema_ckpt_keep`` is unset,
        the EMA family inherits ``max_ckpt_keep``.
    num_steps : int
        The resolved run length, needed to turn ``ckpt_keep_ratio`` into a
        keep count.
    ema_prefix : str or Path
        Checkpoint prefix of the EMA family, derived by the backend from
        ``save_ckpt``.
    rank : int, optional
        Global rank. Only the chief creates directories. The resolved
        retention is reported by each node's local chief when available.
    suffix : str, optional
        Backend checkpoint suffix, including the leading dot.
    run_on_chief : callable, optional
        Execute layout preparation on rank zero and synchronize failures.

    Returns
    -------
    tuple[CheckpointStore, CheckpointStore]
        The periodic store and the EMA store.
    """
    save_dir = training_params.get("save_dir")
    save_freq = int(training_params.get("save_freq", 1000))
    max_keep = int(training_params.get("max_ckpt_keep", 5))
    configured_ema_max_keep = training_params.get("ema_ckpt_keep")
    ema_max_keep = (
        max_keep if configured_ema_max_keep is None else int(configured_ema_max_keep)
    )
    ckpt_keep_ratio = training_params.get("ckpt_keep_ratio")

    keep_ckpt_count = resolve_keep_ckpt_count(ckpt_keep_ratio, num_steps, save_freq)
    if keep_ckpt_count is not None:
        max_keep = keep_ckpt_count
        ema_max_keep = keep_ckpt_count
        if is_node_main_process(rank):
            log.info(
                "Resolved checkpoint retention to %d from ckpt_keep_ratio=%s "
                "(num_steps=%d, save_freq=%d).",
                keep_ckpt_count,
                ckpt_keep_ratio,
                num_steps,
                save_freq,
            )

    directory = Path(save_dir) if save_dir else None
    prefix = Path(training_params.get("save_ckpt", "model.ckpt"))
    store = CheckpointStore(
        prefix,
        save_dir=directory,
        max_keep=max_keep,
        pointer_file=prefix.parent / "checkpoint" if suffix == ".jax" else "checkpoint",
        suffix=suffix,
    )
    ema_store = CheckpointStore(
        ema_prefix,
        save_dir=directory,
        max_keep=ema_max_keep,
        suffix=suffix,
    )
    stores = [store, ema_store] if training_params.get("enable_ema") else [store]
    if run_on_chief is not None:
        run_on_chief(
            lambda: _prepare_stores(stores), operation="checkpoint layout preparation"
        )
    elif rank == 0:
        _prepare_stores(stores)
    return store, ema_store
