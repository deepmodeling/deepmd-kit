# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication and retention of periodic and validation checkpoints.

Each checkpoint family owns its file names. Replacements and removals remain
reversible until the restart pointer or the validation log has been written.
"""

from __future__ import (
    annotations,
)

import logging
import os
import re
import shutil
import stat
from contextlib import (
    ExitStack,
    contextmanager,
)
from dataclasses import (
    dataclass,
    field,
)
from math import (
    ceil,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
    mkdtemp,
)
from typing import (
    TYPE_CHECKING,
    Any,
)
from uuid import (
    uuid4,
)

from deepmd.files import (
    check_output_paths,
)
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.pretrained import (
    MODEL_SUFFIXES,
)
from deepmd.train.progress import (
    EMA_CHECKPOINT_KEY,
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
    "BEST_CKPT_PREFIX",
    "EMA_BEST_CKPT_PREFIX",
    "EMA_CHECKPOINT_KEY",
    "BestCheckpointRecord",
    "BestCheckpointStore",
    "CheckpointStore",
    "build_checkpoint_stores",
    "check_checkpoint_conflicts",
    "check_checkpoint_output",
    "checkpoint_files",
    "get_ema_checkpoint_prefix",
    "get_ema_validation_log_path",
    "publish_checkpoint",
    "resolve_keep_ckpt_count",
]


BEST_CKPT_PREFIX = "best.ckpt"
EMA_BEST_CKPT_PREFIX = "best_ema.ckpt"
_FILE_ID = r"[0-9a-f]{32}"


def _append_suffix(path_like: str | Path, suffix: str) -> Path:
    """Append a suffix before the final file suffix when present."""
    path = Path(path_like)
    if path.suffix:
        return path.with_name(f"{path.stem}{suffix}{path.suffix}")
    return path.with_name(f"{path.name}{suffix}")


def get_ema_checkpoint_prefix(save_ckpt: str | Path) -> str:
    """Derive the EMA checkpoint prefix from the regular checkpoint prefix."""
    return str(_append_suffix(save_ckpt, "_ema"))


def get_ema_validation_log_path(full_val_file: str | Path) -> Path:
    """Derive the EMA validation log path from the regular validation log path."""
    return _append_suffix(full_val_file, "_ema")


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
        self._best_directory = (
            self.directory / f"{self.prefix.name}.best"
            if save_dir is not None
            else self.prefix.parent
        )
        self.max_keep = int(max_keep)
        self.suffix = suffix
        self.pointer_file = Path(pointer_file) if pointer_file is not None else None

    @property
    def alias(self) -> Path:
        """Return the stable name of this checkpoint family."""
        return self.prefix.with_name(self.prefix.name + self.suffix)

    def best_directory(self, override: str | Path | None = None) -> Path:
        """Resolve the validation directory relative to this run's outputs."""
        return Path(override) if override else self._best_directory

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

    def _numbered(self) -> Iterator[tuple[Path, int]]:
        for path in self.directory.glob(f"*{self.suffix}"):
            step = self.step_of(path)
            if step is not None and _is_checkpoint(path):
                yield path, step

    def latest(self) -> tuple[Path | None, int]:
        """Find the highest numbered checkpoint, or return (None, 0) if absent."""
        return max(self._numbered(), key=lambda item: item[1], default=(None, 0))

    def _stage_aliases(
        self, transaction: _CheckpointTransaction, path: Path, source: Path
    ) -> None:
        """Stage the stable name and the restart pointer."""
        alias = self.alias
        pending = transaction.stage(alias)
        if os.name != "nt":
            pending.symlink_to(
                os.path.relpath(_entry_path(path), alias.parent.resolve())
            )
        else:
            shutil.copyfile(source, pending)
        if self.pointer_file is not None:
            pointer = transaction.stage(self.pointer_file)
            pointer.write_text(str(path))

    def _prune(self, current_step: int, transaction: _CheckpointTransaction) -> None:
        """Keep the current step and its most recent predecessors.

        Higher steps belong to an earlier run over the same directory. They
        cannot displace the current checkpoint from the retention window.
        """
        if self.max_keep < 1:
            return
        current = self.path_for(current_step)
        retained = []
        for path, step in self._numbered():
            if step > current_step:
                transaction.remove(path)
            elif path != current:
                retained.append((step, path))
        retained.sort()
        excess = max(0, len(retained) + 1 - self.max_keep)
        for _, path in retained[:excess]:
            transaction.remove(path)


@dataclass(order=True, frozen=True)
class BestCheckpointRecord:
    """A published checkpoint ordered by score and step, identified by file."""

    metric: float
    step: int
    file_id: str = field(default_factory=lambda: uuid4().hex, compare=False)

    def __post_init__(self) -> None:
        if not re.fullmatch(_FILE_ID, self.file_id):
            raise ValueError(
                f"Invalid validation checkpoint identifier {self.file_id!r}"
            )


def _ranked_pattern(prefixes: Sequence[str], suffix: str) -> re.Pattern[str]:
    """Recognize ranked files, including names without a publication identifier."""
    names = "|".join(map(re.escape, prefixes))
    return re.compile(
        rf"(?:{names})(?:\.(?:(?P<file_id>{_FILE_ID})|[0-9a-f]{{16}}))?"
        rf"-(?P<step>\d+)\.t-\d+{re.escape(suffix)}"
    )


class BestCheckpointStore:
    """Manage only the checkpoint files recorded by one validation ranking."""

    def __init__(self, directory: Path, prefix: str, suffix: str = ".pt") -> None:
        self.directory = directory
        self.prefix = prefix
        self.suffix = suffix

    def path_for(self, record: BestCheckpointRecord, rank: int) -> Path:
        """Return the name of a particular publication at its current rank."""
        name = f"{self.prefix}.{record.file_id}-{record.step}.t-{rank}{self.suffix}"
        return self.directory / name

    def _ranked_paths(self, records: Sequence[BestCheckpointRecord]) -> dict[str, Path]:
        return {
            record.file_id: self.path_for(record, rank)
            for rank, record in enumerate(records, start=1)
        }

    def restore(
        self, history: Sequence[BestCheckpointRecord], max_keep: int
    ) -> list[BestCheckpointRecord]:
        """Find the recorded publications even if a later pass changed their ranks."""
        self.directory.mkdir(parents=True, exist_ok=True)
        if not history:
            return []
        steps = {r.file_id: r.step for r in history}
        if len(steps) != len(history):
            raise ValueError("Duplicate publication in validation checkpoint ranking.")
        pattern = _ranked_pattern([self.prefix], self.suffix)
        available = {}
        for path in self.directory.iterdir():
            match = pattern.fullmatch(path.name)
            if match is None or match["file_id"] not in steps:
                continue
            key = match["file_id"]
            if steps[key] != int(match["step"]) or not _is_checkpoint(path):
                continue
            if key in available:
                raise ValueError(f"Duplicate validation checkpoint {path}")
            available[key] = path
        kept = [record for record in history if record.file_id in available][:max_keep]
        with _checkpoint_transaction() as transaction:
            self._reconcile(available, kept, transaction)
        return kept

    @contextmanager
    def stage(self, candidate: BestCheckpointRecord, rank: int) -> Iterator[Path]:
        """Reserve a private writer path with the candidate's final basename."""
        with TemporaryDirectory(dir=self.directory, prefix=".validation-") as workspace:
            yield Path(workspace) / self.path_for(candidate, rank).name

    @contextmanager
    def publish(
        self,
        staged: Path,
        previous: Sequence[BestCheckpointRecord],
        records: Sequence[BestCheckpointRecord],
    ) -> Iterator[Path]:
        """Publish the ranked files and commit when the validation log succeeds."""
        destination = self.directory / staged.name
        paths = self._ranked_paths(previous)
        for path in paths.values():
            if not _is_checkpoint(path):
                raise FileNotFoundError(f"Ranked checkpoint disappeared: {path}")
        if _mode(destination):
            raise FileExistsError(f"Cannot publish checkpoint at {destination}")
        with _checkpoint_transaction() as transaction:
            transaction.replace(staged, destination)
            self._reconcile(paths, records, transaction)
            yield destination

    def _reconcile(
        self,
        paths: Mapping[str, Path],
        records: Sequence[BestCheckpointRecord],
        transaction: _CheckpointTransaction,
    ) -> None:
        expected = self._ranked_paths(records)
        # A rank change retains the publication identity. A different file
        # at the target rank can belong to a separate continuation.
        for key, path in paths.items():
            destination = expected.get(key)
            if destination == path:
                continue
            if destination is None:
                transaction.remove(path)
            elif _mode(destination):
                raise FileExistsError(f"Cannot rank checkpoint at {destination}")
            else:
                transaction.move(path, destination)


def _mode(path: Path) -> int:
    """Inspect the directory entry itself, including a dangling symlink."""
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return 0


def _is_checkpoint(path: Path) -> bool:
    """Only regular files are eligible for checkpoint retention and pruning."""
    return stat.S_ISREG(_mode(path))


def check_checkpoint_conflicts(
    paths: Sequence[Path],
    stores: Sequence[CheckpointStore] = (),
    *,
    best_directory: Path | None = None,
) -> None:
    """Protect numbered and ranked checkpoints from other training files."""
    ranked = _ranked_pattern((BEST_CKPT_PREFIX, EMA_BEST_CKPT_PREFIX), ".pt")

    def reserved(path: Path) -> bool:
        if any(store.holds(path) for store in stores):
            return True
        # Restoring a ranking can create a target that a dangling log symlink
        # already points to. Published files remain protected during a pause.
        match = ranked.fullmatch(path.name)
        return (
            best_directory is not None
            and match is not None
            and path.parent.resolve() == best_directory.resolve()
            and (match["file_id"] is not None or _is_checkpoint(path))
        )

    linked = []
    for path in paths:
        resolved = path.resolve()
        if reserved(path) or reserved(resolved):
            raise ValueError(f"Training file {path} conflicts with a checkpoint")
        try:
            entry = resolved.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(entry.st_mode) and entry.st_nlink > 1:
            linked.append(path)

    # A hard link can have an unrelated name. Enumerate checkpoints only
    # when another training file shares its inode with a second directory entry.
    if linked:
        directories = {store.directory for store in stores}
        if best_directory is not None:
            directories.add(best_directory)
        files = (
            path
            for directory in directories
            for path in directory.glob("*")
            if reserved(path) and _is_checkpoint(path)
        )
        check_output_paths(linked, files)


def _check_destination(path: Path) -> int:
    """Return the entry mode if publishing a checkpoint file is safe."""
    mode = _mode(path)
    if not mode or stat.S_ISLNK(mode) or stat.S_ISREG(mode):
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
    outputs: list[Path] = []
    for store in stores:
        if store.pointer_file is not None:
            outputs.append(store.pointer_file)
        outputs.append(store.alias)
        if step is not None:
            outputs.append(store.path_for(step))

    # Resolve parents only. Resolving an alias itself would conflate a valid
    # existing symlink with the numbered checkpoint it points to.
    reserved: set[Path] = set()
    for path in outputs:
        entry = _entry_path(path)
        if entry in reserved:
            raise ValueError(f"Duplicate checkpoint output: {path}")
        reserved.add(entry)
    folders = {s.directory for s in stores} | {s.prefix.parent for s in stores}
    # A directory cannot also be a numbered checkpoint file.
    for folder in folders:
        for parent in (folder, *folder.parents):
            if _entry_path(parent) in reserved or any(
                store.holds(parent) for store in stores
            ):
                raise ValueError(
                    f"Checkpoint directory {folder} conflicts with output {parent}"
                )
    for path in outputs:
        _check_destination(path)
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
            self.replace(source, target)

    def replace(self, source: Path, target: Path) -> None:
        """Replace one entry atomically while keeping its old inode for rollback."""
        mode = source.lstat().st_mode
        if not stat.S_ISLNK(mode) and not stat.S_ISREG(mode):
            raise ValueError(f"Unrecognized staged checkpoint: {source}")
        if not _check_destination(target):
            self.move(source, target)
            return
        # Back up a symlink itself, including a dangling link.
        previous = self._temporary(target)
        os.link(target, previous, follow_symlinks=False)
        source.replace(target)
        self.rollback.callback(previous.replace, target)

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
        for store in stores:
            store._prune(step, transaction)


def check_checkpoint_output(source: str, output: str) -> None:
    """Reserve a separate training checkpoint for an edited set of weights."""
    if output.endswith(MODEL_SUFFIXES) and not output.endswith(".pt"):
        raise ValueError(
            f"Expected a .pt checkpoint output, got {output!r}. "
            "Run dp freeze to create a deployment model."
        )
    check_output_paths([output], [source])


def publish_checkpoint(staged: Path, destination: Path) -> None:
    """Publish a complete standalone checkpoint."""
    with _checkpoint_transaction() as transaction:
        transaction.replace(staged, destination)


def resolve_keep_ckpt_count(
    ckpt_keep_ratio: float | None, num_steps: int, save_freq: int
) -> int | None:
    """Convert a checkpoint-retention ratio into a sliding-window keep count.

    Count the final checkpoint once, even when it falls between save intervals.
    Keep the newest ``ceil(ckpt_keep_ratio * count)`` checkpoints, with a minimum
    of one.

    Parameters
    ----------
    ckpt_keep_ratio : float or None
        Fraction of the scheduled checkpoints to retain. ``None`` leaves the
        keep count unchanged.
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
    ema_prefix: str | Path | None = None,
    rank: int = 0,
    suffix: str = ".pt",
    run_on_chief: Callable[..., None] | None = None,
) -> tuple[CheckpointStore, CheckpointStore]:
    """Build the checkpoint stores of a training run.

    A run keeps two families of checkpoints: the periodic ones, which carry
    the live weights and the state needed to resume, and the EMA ones, which
    carry smoothed weights only. They share a directory and differ in prefix,
    retention and whether they own the pointer file. The restart pointer
    lives beside the stable name, even when numbered files use a separate
    directory.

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
    ema_prefix : str or Path, optional
        Override the EMA checkpoint prefix derived from ``save_ckpt``.
    rank : int, optional
        Global rank. Only the chief creates directories. The resolved
        retention is reported by each node's local chief when available.
    suffix : str, optional
        Checkpoint file suffix, including the leading dot.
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
        pointer_file=prefix.parent / "checkpoint",
        suffix=suffix,
    )
    ema_store = CheckpointStore(
        get_ema_checkpoint_prefix(prefix) if ema_prefix is None else ema_prefix,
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
