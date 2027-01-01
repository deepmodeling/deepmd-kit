# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication and retention of periodic and validation checkpoints.

Each checkpoint family owns its file names. Replacements and removals remain
reversible until the restart pointer or the validation log has been written.
"""

from __future__ import (
    annotations,
)

import filecmp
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
from fractions import (
    Fraction,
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
    append_file,
    check_output_paths,
)
from deepmd.loggers import (
    is_node_main_process,
    log_destinations,
)
from deepmd.pretrained import (
    MODEL_SUFFIXES,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )

log = logging.getLogger(__name__)

__all__ = [
    "BEST_CKPT_PREFIX",
    "EMA_BEST_CKPT_PREFIX",
    "BestCheckpointRecord",
    "BestCheckpointStore",
    "CheckpointStore",
    "build_checkpoint_stores",
    "check_checkpoint_conflicts",
    "check_checkpoint_layout",
    "check_checkpoint_output",
    "checkpoint_files",
    "ema_path",
    "publish_checkpoint",
    "resolve_keep_ckpt_count",
    "write_validation_log",
]


BEST_CKPT_PREFIX = "best.ckpt"
EMA_BEST_CKPT_PREFIX = "best_ema.ckpt"
_FILE_ID = r"[0-9a-f]{32}"
_STEP = r"0|[1-9][0-9]*"


def ema_path(path: str | Path) -> Path:
    """Insert the EMA label before the last suffix of a checkpoint prefix or log."""
    path = Path(path)
    return path.with_name(f"{path.stem}_ema{path.suffix}")


def _entry_path(path: Path) -> Path:
    """Resolve the containing directory without following the entry being replaced."""
    return path.parent.resolve() / path.name


class CheckpointStore:
    """Publish numbered weights, their stable alias and an optional restart pointer.

    The alias and restart pointer stay beside the prefix. An explicit save
    directory holds the numbered weights and a private validation directory.
    A nonpositive retention count leaves every checkpoint in place.
    """

    def __init__(
        self,
        prefix: str | Path,
        *,
        save_dir: Path | None = None,
        max_keep: int = 5,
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
        self._published: dict[int, os.stat_result] = {}
        self._numbered_name = re.compile(
            rf"{re.escape(self.prefix.name)}-({_STEP})\.pt"
        )
        self.pointer_file = Path(pointer_file) if pointer_file is not None else None

    @property
    def alias(self) -> Path:
        """Return the stable name of this checkpoint family."""
        return self.prefix.with_name(self.prefix.name + ".pt")

    def best_directory(self, override: str | Path | None = None) -> Path:
        """Resolve the validation directory relative to this run's outputs."""
        return Path(override) if override else self._best_directory

    def path_for(self, step: int) -> Path:
        """Return the numbered checkpoint for a training step."""
        return self.directory / f"{self.prefix.name}-{step}.pt"

    def step_of(self, path: Path) -> int | None:
        """Recognize only the ASCII decimal representation emitted by path_for."""
        match = self._numbered_name.fullmatch(path.name)
        return int(match[1]) if match else None

    def holds(self, path: Path) -> bool:
        """Whether the path belongs to the numbered family in this directory."""
        return (
            self.step_of(path) is not None
            and path.parent.resolve() == self.directory.resolve()
        )

    def _owns(self, step: int) -> bool:
        """Check the entry and revision before retiring a published file."""
        saved = self._published.get(step)
        if saved is None:
            return False
        try:
            current = self.path_for(step).lstat()
        except FileNotFoundError:
            return False
        return (
            os.path.samestat(current, saved)
            and current.st_mtime_ns == saved.st_mtime_ns
            and current.st_size == saved.st_size
        )

    def check_targets(self, start: int, stop: int, frequency: int) -> None:
        """Reject occupied scheduled names before opening the run's outputs."""
        if stop <= start:
            return
        for path in self.directory.glob("*.pt"):
            step = self.step_of(path)
            if step is None or not start < step <= stop:
                continue
            if step == stop or (frequency > 0 and step % frequency == 0):
                raise FileExistsError(
                    f"Checkpoint {path} already exists. Choose a separate save_dir."
                )

    def _check_alias(self, previous: Path | None) -> None:
        """Recognize only stable names referring to a numbered publication."""
        alias = self.alias
        if not _mode(alias):
            return
        if previous is not None and _alias_matches(alias, previous):
            return
        if os.name == "nt":
            if any(
                self.step_of(path) is not None and _alias_matches(alias, path)
                for path in self.directory.glob("*.pt")
            ):
                return
        elif alias.is_symlink():
            target = alias.parent / alias.readlink()
            if self.holds(target) and _is_checkpoint(target):
                return
        raise FileExistsError(f"Unrecognized checkpoint alias at {alias}.")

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

    def _retain(
        self, step: int, transaction: _CheckpointTransaction
    ) -> dict[int, os.stat_result]:
        """Propose this family's retention window without adopting it on failure."""
        if self.max_keep < 1:
            return {}
        retained = {**self._published, step: self.path_for(step).lstat()}
        for expired in list(retained)[: -self.max_keep]:
            del retained[expired]
            if self._owns(expired):
                transaction.remove(self.path_for(expired))
        return retained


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


def _ranked_pattern(prefixes: Sequence[str]) -> re.Pattern[str]:
    """Recognize ranked files, including names without a publication identifier."""
    names = "|".join(map(re.escape, prefixes))
    return re.compile(
        rf"(?:{names})(?:\.(?:(?P<file_id>{_FILE_ID})|[0-9a-f]{{16}}))?"
        rf"-(?P<step>{_STEP})\.t-[1-9][0-9]*\.pt"
    )


class BestCheckpointStore:
    """Manage only the checkpoint files recorded by one validation ranking."""

    def __init__(self, directory: Path, prefix: str) -> None:
        self.directory = directory
        self.prefix = prefix

    def path_for(self, record: BestCheckpointRecord, rank: int) -> Path:
        """Return the name of a particular publication at its current rank."""
        name = f"{self.prefix}.{record.file_id}-{record.step}.t-{rank}.pt"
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
        pattern = _ranked_pattern([self.prefix])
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


def _alias_matches(alias: Path, target: Path) -> bool:
    if not _is_checkpoint(target):
        return False
    if os.name == "nt":
        return _is_checkpoint(alias) and filecmp.cmp(alias, target, shallow=False)
    return alias.is_symlink() and alias.resolve() == _entry_path(target)


def _read_pointer(pointer: Path) -> Path:
    """Recognize a restart pointer only with a matching stable alias."""
    if _is_checkpoint(pointer):
        with pointer.open("rb") as stream:
            name = os.fsdecode(stream.read(4096))
        target = Path(name)
        match = re.fullmatch(rf"(.+)-({_STEP})\.pt", target.name)
        if match and _alias_matches(pointer.parent / f"{match[1]}.pt", target):
            return target
    raise FileExistsError(f"Unrecognized checkpoint pointer at {pointer}.")


def _check_references(stores: Sequence[CheckpointStore]) -> None:
    """Check both members of the prior publication, even after a directory change."""
    pointer = stores[0].pointer_file
    saved = _read_pointer(pointer) if pointer is not None and _mode(pointer) else None
    step = stores[0].step_of(saved) if saved is not None else None
    for store in stores:
        previous = (
            saved.parent / store.path_for(step).name
            if saved is not None and step is not None
            else None
        )
        store._check_alias(previous)


def check_checkpoint_conflicts(
    paths: Sequence[Path],
    stores: Sequence[CheckpointStore] = (),
    *,
    best_directory: Path | None = None,
) -> None:
    """Protect numbered and ranked checkpoints from other training files."""
    ranked = _ranked_pattern((BEST_CKPT_PREFIX, EMA_BEST_CKPT_PREFIX))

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

    linked = {}
    for path in paths:
        # Replacing any named link along the route can redirect a training input.
        current = _entry_path(path)
        seen = set()
        while current not in seen:
            if reserved(current):
                raise ValueError(f"Training file {path} conflicts with a checkpoint")
            if not current.is_symlink():
                break
            seen.add(current)
            current = _entry_path(current.parent / current.readlink())
        try:
            entry = current.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(entry.st_mode) and entry.st_nlink > 1:
            linked[entry.st_dev, entry.st_ino] = path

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
        check_output_paths(linked.values(), files)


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


def check_checkpoint_layout(stores: Sequence[CheckpointStore], step: int) -> set[Path]:
    """Return the required directories after reserving every output name."""
    outputs: list[Path] = []
    for store in stores:
        if store.pointer_file is not None:
            outputs.append(store.pointer_file)
        outputs.append(store.alias)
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
    _check_references(stores)
    return folders


@dataclass
class _CheckpointTransaction:
    """Keep every displaced entry recoverable until the entire save succeeds."""

    workspace: ExitStack
    rollback: ExitStack
    pending: list[tuple[Path, Path]]

    def temporary(self, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        directory = mkdtemp(dir=target.parent, prefix=".checkpoint-")
        self.workspace.callback(shutil.rmtree, directory)
        return Path(directory) / target.name

    def stage(self, target: Path) -> Path:
        source = self.temporary(target)
        self.pending.append((source, target))
        return source

    def publish(self) -> None:
        for source, target in self.pending:
            self.replace(source, target)

    def install(self, source: Path, target: Path) -> None:
        """Publish a numbered file only if its destination is still vacant."""
        if not _is_checkpoint(source):
            raise ValueError(f"Expected a regular staged checkpoint at {source}.")
        os.link(source, target)
        self.rollback.callback(target.unlink)

    def replace(self, source: Path, target: Path) -> None:
        """Replace one entry atomically while keeping its old inode for rollback."""
        mode = source.lstat().st_mode
        if not stat.S_ISLNK(mode) and not stat.S_ISREG(mode):
            raise ValueError(f"Unrecognized staged checkpoint: {source}")
        if not _check_destination(target):
            self.move(source, target)
            return
        # Back up a symlink itself, including a dangling link.
        previous = self.temporary(target)
        os.link(target, previous, follow_symlinks=False)
        source.replace(target)
        self.rollback.callback(previous.replace, target)

    def move(self, source: Path, target: Path) -> None:
        source.replace(target)
        self.rollback.callback(target.rename, source)

    def remove(self, path: Path) -> None:
        """Keep displaced checkpoints recoverable until publication succeeds."""
        previous = self.temporary(path)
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
    check_checkpoint_layout(stores, step)
    paths = [store.path_for(step) for store in stores]
    with _checkpoint_transaction() as transaction:
        staged = [transaction.temporary(path) for path in paths]
        yield staged
        _check_references(stores)
        # The first family owns the restart pointer, published last.
        for index in reversed(range(len(stores))):
            stores[index]._stage_aliases(transaction, paths[index], staged[index])
        for store, source, target in zip(stores, staged, paths, strict=True):
            if store._owns(step):
                transaction.replace(source, target)
            else:
                transaction.install(source, target)
        transaction.publish()
        windows = [store._retain(step, transaction) for store in stores]
    for store, retained in zip(stores, windows, strict=True):
        store._published = retained


def write_validation_log(path: Path, text: str, *, append: bool) -> None:
    """Preserve prior rows if writing or closing a validation log fails."""
    if append and path.is_file():
        with append_file(path) as stream:
            stream.write(text.encode())
    else:
        with _checkpoint_transaction() as transaction:
            transaction.stage(path).write_text(text)
            transaction.publish()


def check_checkpoint_output(source: str, output: str) -> None:
    """Reserve a separate training checkpoint for an edited set of weights."""
    if output.endswith(MODEL_SUFFIXES) and not output.endswith(".pt"):
        raise ValueError(
            f"Expected a .pt checkpoint output, got {output!r}. "
            "Run dp freeze to create a deployment model."
        )
    check_output_paths([output, *log_destinations()], [source])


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
    total_ckpts = -(-num_steps // save_freq) if save_freq > 0 else 1
    return max(1, ceil(Fraction(str(ckpt_keep_ratio)) * total_ckpts))


def build_checkpoint_stores(
    training_params: Mapping[str, Any],
    *,
    num_steps: int,
    rank: int = 0,
) -> tuple[CheckpointStore, CheckpointStore]:
    """Build periodic and EMA stores with a shared directory and separate windows.

    Only the periodic store owns the restart pointer. EMA inherits the
    periodic retention count unless configured independently. A retention
    ratio determines the window for both families.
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
    )
    ema_store = CheckpointStore(
        ema_path(prefix),
        save_dir=directory,
        max_keep=ema_max_keep,
    )
    return store, ema_store
