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

import filecmp
import logging
import os
import shutil
from contextlib import (
    ExitStack,
    contextmanager,
)
from math import (
    ceil,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.common import (
    symlink_prefix_files,
)
from deepmd.loggers import (
    is_node_main_process,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )

log = logging.getLogger(__name__)

__all__ = ["CheckpointStore", "build_checkpoint_stores", "resolve_keep_ckpt_count"]


CHECKPOINT_WORKSPACE = ".deepmd-checkpoints"


@contextmanager
def staged_checkpoint(path: Path, *, family: str) -> Iterator[Path]:
    """Reserve one reusable staging slot per single-writer checkpoint family."""
    workspace = path.parent / CHECKPOINT_WORKSPACE
    workspace.mkdir(parents=True, exist_ok=True)
    staged = workspace / (family + ".pending")
    staged.unlink(missing_ok=True)
    try:
        yield staged
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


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

    def prepare(self) -> None:
        """Create the directories receiving the checkpoints and the symlinks."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix.parent.mkdir(parents=True, exist_ok=True)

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

    @property
    def latest(self) -> Path:
        """The canonical restart path in the numbered checkpoint directory."""
        return self.directory / (self.prefix.name + self.suffix)

    @property
    def aliases(self) -> tuple[Path, ...]:
        """The canonical alias and, when distinct, the prefix alias."""
        legacy = self.prefix.parent / self.latest.name
        if legacy.parent.resolve() == self.directory.resolve():
            return (self.latest,)
        return self.latest, legacy

    def _owns_alias(self, alias: Path) -> bool:
        """Recognize both direct numbered links and links via the canonical alias."""
        if alias.is_symlink():
            target = alias.parent / alias.readlink()
            return self.holds(target) or (
                alias != self.latest
                and target.parent.resolve() == self.directory.resolve()
                and target.name == self.latest.name
            )
        if not alias.exists():
            return True
        # Copying a checkpoint directory can dereference the restart links.
        return self.matching_checkpoint(alias, self.directory) is not None

    def matching_checkpoint(self, alias: Path, directory: Path) -> Path | None:
        """Identify a numbered checkpoint copied to an alias."""
        if alias.is_file():
            for path in directory.iterdir():
                if (
                    self.step_of(path) is not None
                    and not path.is_symlink()
                    and path.is_file()
                    and filecmp.cmp(alias, path, shallow=False)
                ):
                    return path
        return None

    def _owns_pointer(self, pointer: Path, restart_model: Path | None) -> bool:
        """Recognize a local pointer or the explicitly resumed step after relocation."""
        if pointer.is_symlink() or not pointer.is_file():
            return False
        target = Path(pointer.read_text().strip())
        return self.holds(target) or (
            restart_model is not None
            and self.holds(restart_model)
            and target.name == restart_model.name
            and restart_model.is_file()
        )

    def validate_family(self) -> None:
        """Reserve numbered names for steps, including copied aliases on Windows."""
        stem, separator, step = self.prefix.name.rpartition("-")
        if stem and separator and step.isdecimal():
            raise ValueError(
                f"Checkpoint prefix {self.prefix} conflicts with a numbered checkpoint"
            )

    @contextmanager
    def publication(
        self, step: int, *, restart_model: Path | None = None
    ) -> Iterator[Path]:
        """Stage a single-file checkpoint and restore prior references on failure."""
        self.validate_family()
        pointer = self.pointer_file
        if pointer is not None and (pointer.exists() or pointer.is_symlink()):
            if not self._owns_pointer(pointer, restart_model):
                raise ValueError(
                    f"Checkpoint pointer {pointer} belongs to another checkpoint family"
                )
        aliases = []
        for alias in self.aliases:
            if self._owns_alias(alias) or (
                restart_model is not None
                and alias == self.latest
                and self.step_of(restart_model) is not None
                and restart_model.is_file()
                and (
                    alias.resolve() == restart_model
                    if alias.is_symlink()
                    else alias.is_file()
                    and filecmp.cmp(alias, restart_model, shallow=False)
                )
            ):
                aliases.append(alias)
            elif restart_model is None or alias == self.latest:
                raise ValueError(
                    f"Checkpoint alias {alias} belongs to another checkpoint family"
                )
        path = self.path_for(step)
        with ExitStack() as cleanup, ExitStack() as rollback:

            def protect(target: Path, role: str) -> None:
                backup = (
                    target.parent
                    / CHECKPOINT_WORKSPACE
                    / f"{self.latest.name}.{role}.previous"
                )
                backup.unlink(missing_ok=True)
                cleanup.callback(backup.unlink, missing_ok=True)
                if target.is_symlink():
                    backup.symlink_to(os.readlink(target))
                elif target.exists():
                    os.link(target, backup)
                else:
                    rollback.callback(target.unlink, missing_ok=True)
                    return
                rollback.callback(os.replace, backup, target)

            with staged_checkpoint(path, family=self.latest.name) as staged:
                yield staged
                protect(path, "step")
            for alias in aliases:
                with staged_checkpoint(alias, family=self.latest.name) as staged:
                    if os.name == "nt":
                        shutil.copyfile(path, staged)
                    else:
                        target = path if alias == self.latest else self.latest
                        staged.symlink_to(
                            os.path.relpath(
                                target.parent.resolve() / target.name,
                                alias.parent.resolve(),
                            )
                        )
                    protect(alias, "alias")
            if self.pointer_file is not None:
                with staged_checkpoint(
                    self.pointer_file, family=self.latest.name
                ) as staged:
                    staged.write_text(str(path))
                    protect(self.pointer_file, "pointer")
            rollback.pop_all()
        try:
            self.prune(path)
        except OSError:
            log.warning(
                "Saved %s but could not prune older checkpoints", path, exc_info=True
            )

    def publish(self, path: Path) -> None:
        """Point the prefix-named files and the pointer file at a checkpoint.

        Parameters
        ----------
        path : Path
            Checkpoint the prefix-named files resolve to from now on.
        """
        self.prefix.parent.mkdir(parents=True, exist_ok=True)
        symlink_prefix_files(str(path.with_suffix("")), str(self.prefix))
        if self.pointer_file is not None:
            self.pointer_file.write_text(str(path))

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
        if self.max_keep < 1:
            return
        current_step = self.step_of(current) if self.holds(current) else None
        retained: list[tuple[int, Path]] = []
        for path in self.directory.glob(f"*{self.suffix}"):
            step = self.step_of(path)
            if step is None or path.is_symlink():
                continue
            if current_step is not None and path.name == current.name:
                continue
            if current_step is not None and step > current_step:
                _remove_checkpoint(path)
            else:
                retained.append((step, path))
        retained.sort(key=lambda item: (item[0], item[1].name))
        # The current checkpoint occupies one slot of the window when this
        # store holds it.
        occupied = 1 if current_step is not None else 0
        excess = max(0, len(retained) + occupied - self.max_keep)
        for _, path in retained[:excess]:
            _remove_checkpoint(path)


def _remove_checkpoint(path: Path) -> None:
    """Remove one managed checkpoint file or directory."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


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
    local_pointer: bool = False,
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
    local_pointer : bool
        Store the restart pointer in the configured save directory.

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
    store = CheckpointStore(
        training_params.get("save_ckpt", "model.ckpt"),
        save_dir=directory,
        max_keep=max_keep,
        pointer_file=directory / "checkpoint"
        if local_pointer and directory
        else "checkpoint",
        suffix=suffix,
    )
    ema_store = CheckpointStore(
        ema_prefix,
        save_dir=directory,
        max_keep=ema_max_keep,
        suffix=suffix,
    )
    if rank == 0:
        store.prepare()
    return store, ema_store
