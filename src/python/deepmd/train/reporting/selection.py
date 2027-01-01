# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full validation during training and retention of the best checkpoints."""

from __future__ import (
    annotations,
)

import logging
import traceback
from dataclasses import (
    dataclass,
    field,
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import numpy as np

from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.metrics.reduction import (
    weighted_average,
)
from deepmd.train.progress.storage import (
    BEST_CKPT_PREFIX,
    BestCheckpointRecord,
    BestCheckpointStore,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Mapping,
    )
    from contextlib import (
        ExitStack,
    )
    from types import (
        TracebackType,
    )

    from deepmd.metrics.reduction import (
        MetricTotal,
    )
    from deepmd.metrics.validation import (
        ValidationReport,
    )
    from deepmd.train.progress.storage import (
        CheckpointTransaction,
    )

log = logging.getLogger(__name__)

TOPK_RECORDS_INFO_KEY = "full_validation_topk_records"
BEST_METRIC_NAME_INFO_KEY = "full_validation_metric"
RANKING_ID_INFO_KEY = "full_validation_ranking_id"
STALE_FULL_VALIDATION_INFO_KEYS = (
    "full_validation_separate",
    "full_validation_topk_records_normalization",
    "full_validation_best_metric",
    "full_validation_best_step",
    "full_validation_best_path",
    "full_validation_best_records",
)


@dataclass(frozen=True)
class FullValidationResult:
    """Result of one full validation run."""

    display_step: int
    metrics: dict[str, float]
    selected_metric_key: str
    selected_metric_value: float
    saved_best_path: str | None


@dataclass
class ValidationStage:
    """Exchange the chief's proposed ranking or its error before collection."""

    action: str
    records: list[BestCheckpointRecord] = field(default_factory=list)
    path: Path | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        message = None
        if isinstance(exc, Exception):
            message = f"Full validation failed {self.action}:\n{traceback.format_exc()}"
        message = self.synchronize(message)
        if message is not None:
            raise RuntimeError(message) from exc

    def synchronize(self, error: str | None) -> str | None:
        """Return the first failure across participating processes."""
        return error


def record_virial_convention(
    state: dict[str, Any],
    symmetric: bool,
    restarting: bool,
) -> None:
    """Check that restored validation scores use the current virial convention."""
    key = "full_validation_symm_virial"
    history_keys = (
        BEST_METRIC_NAME_INFO_KEY,
        TOPK_RECORDS_INFO_KEY,
        *STALE_FULL_VALIDATION_INFO_KEYS,
    )
    previous = state.get(key, False)
    if (
        restarting
        and (key in state or any(k in state for k in history_keys))
        and previous != symmetric
    ):
        raise ValueError(
            "Cannot resume full validation with a different symm_virial: "
            f"checkpoint={previous}, loss={symmetric}. "
            "Start a new training run to compare scores under a new convention."
        )
    if symmetric or key in state:
        state[key] = symmetric


class FullValidator:
    """Rank checkpoints at validation intervals.

    Each iteration of ``batches`` must start a fresh evaluation with the
    current weights and yield additive error totals and their effective
    counts per batch.
    """

    def __init__(
        self,
        *,
        report: ValidationReport,
        state_store: dict[str, Any],
        num_steps: int,
        rank: int,
        restart_training: bool,
        batches: Iterable[Mapping[str, MetricTotal]],
        start_step: int,
        full_val_file: str | Path,
        ranking_id: str | None = None,
        validation_freq: int = 5000,
        save_best: bool = True,
        max_best_ckpt: int = 1,
        stage: type[ValidationStage] = ValidationStage,
        checkpoint_dir: Path | None = None,
        best_checkpoint_prefix: str = BEST_CKPT_PREFIX,
        emit_best_save_log: bool = True,
    ) -> None:
        self.stage = stage
        self.batches = batches
        self.report = report
        record_virial_convention(state_store, report.symm_virial, restart_training)
        self.state_store = state_store
        self.rank = rank
        self.emit_best_save_log = emit_best_save_log

        self.validation_freq = int(validation_freq)
        self.save_best = bool(save_best)
        self.max_best_ckpt = int(max_best_ckpt)
        self.metric_name = report.metric_name
        self.metric_key = report.metric_key
        self.ranking_id = report.ranking_id() if ranking_id is None else ranking_id
        self._resume_ranking = (
            restart_training and state_store.get(RANKING_ID_INFO_KEY) == self.ranking_id
        )
        self.store = BestCheckpointStore(
            Path(checkpoint_dir) if checkpoint_dir is not None else Path("."),
            best_checkpoint_prefix,
        )
        self.full_val_file = Path(full_val_file)
        self.start_step = start_step
        self.step_column_width = max(len("step"), len(str(num_steps)))
        self._append = restart_training
        self._header = report.format_header(self.step_column_width)

    def restore(self, source: Path | None = None) -> None:
        """Reconcile retained files only after all training paths are validated."""
        self.topk_records: list[BestCheckpointRecord] = []
        if not self.save_best:
            return
        with self.stage("while restoring best checkpoints") as restored:
            if self.rank == 0:
                history = self._load_topk_records() if self._resume_ranking else []
                restored.records = self.store.restore(
                    history, self.max_best_ckpt, source
                )
        self.topk_records = restored.records
        for key in STALE_FULL_VALIDATION_INFO_KEYS:
            self.state_store.pop(key, None)
        # A ranking supersedes the recorded one only on its first publication.
        if self._resume_ranking:
            self.state_store.update(self._ranking_state(self.topk_records))

    def should_run(self, display_step: int) -> bool:
        """Check whether the current step should trigger full validation."""
        if display_step < self.start_step:
            return False
        return (display_step - self.start_step) % self.validation_freq == 0

    def propose(self, display_step: int, workspace: ExitStack) -> ValidationProposal:
        """Agree on the candidate without changing the published ranking."""
        result = None
        with self.stage("during evaluation") as selection:
            if self.rank == 0:
                result = self._evaluate(display_step)
                if self.save_best:
                    self._select_checkpoint(result, selection, workspace)
                if selection.path is not None:
                    result = replace(
                        result,
                        saved_best_path=str(self.store.directory / selection.path.name),
                    )
        return ValidationProposal(self, result, selection.path, selection.records)

    def _evaluate(self, display_step: int) -> FullValidationResult:
        """Rank a model only by a finite score from observed validation labels."""
        # Validation readers can consume the same RNG as the training sampler.
        with preserve_training_data_progress({}):
            metrics = weighted_average(self.batches)
        if self.metric_key not in metrics:
            raise RuntimeError(
                "The selected full validation metric is unavailable on the "
                f"validation dataset: {self.metric_name.upper()}."
            )
        value = float(metrics[self.metric_key])
        if not np.isfinite(value):
            raise RuntimeError(
                f"Non-finite full validation metric at batch {display_step}: "
                f"{self.metric_name.upper()} = {value}."
            )
        return FullValidationResult(
            display_step=display_step,
            metrics=metrics,
            selected_metric_key=self.metric_key,
            selected_metric_value=value,
            saved_best_path=None,
        )

    def _select_checkpoint(
        self,
        result: FullValidationResult,
        selection: ValidationStage,
        workspace: ExitStack,
    ) -> None:
        """Propose a ranking without publishing it or touching retained checkpoints."""
        candidate = BestCheckpointRecord(
            result.selected_metric_value, result.display_step
        )
        records = [
            record for record in self.topk_records if record.step != candidate.step
        ]
        records.append(candidate)
        records.sort()
        records = records[: self.max_best_ckpt]
        if candidate not in records:
            return
        rank = records.index(candidate)
        selection.path, records[rank] = workspace.enter_context(
            self.store.stage(candidate, rank + 1)
        )
        selection.records = records

    def _ranking_state(self, records: list[BestCheckpointRecord]) -> dict[str, Any]:
        """Encode the ranking fields shared by the writer and the live state."""
        return {
            BEST_METRIC_NAME_INFO_KEY: self.metric_name,
            RANKING_ID_INFO_KEY: self.ranking_id,
            TOPK_RECORDS_INFO_KEY: [
                {
                    "metric": r.metric,
                    "step": r.step,
                    "file_id": r.file_id,
                    "origin": r.origin,
                    "protected": r.protected,
                }
                for r in records
            ],
        }

    def _load_topk_records(self) -> list[BestCheckpointRecord]:
        """Load top-K records from the configured state store."""
        raw_records = self.state_store[TOPK_RECORDS_INFO_KEY]
        if not isinstance(raw_records, list):
            raise ValueError("Expected a list of ranked validation checkpoints.")
        records = []
        steps = set()
        for raw_record in raw_records:
            # A score without a file identifier cannot authorize a replacement.
            if "file_id" not in raw_record:
                continue
            record = BestCheckpointRecord(
                metric=float(raw_record["metric"]),
                step=int(raw_record["step"]),
                file_id=raw_record["file_id"],
                origin=raw_record["origin"],
                protected=raw_record["protected"],
            )
            if not np.isfinite(record.metric):
                raise ValueError(f"Non-finite validation score at step {record.step}.")
            if record.step in steps:
                raise ValueError(f"Duplicate validation score for step {record.step}.")
            steps.add(record.step)
            records.append(record)
        records.sort()
        return records


@dataclass(frozen=True)
class ValidationProposal:
    """One validation result and its candidate for the current checkpoint."""

    validator: FullValidator
    result: FullValidationResult | None
    path: Path | None
    records: list[BestCheckpointRecord]

    @property
    def state(self) -> dict[str, Any]:
        """Return the ranking to serialize with this step's weights."""
        return self.validator._ranking_state(self.records) if self.path else {}

    def publish(self, transaction: CheckpointTransaction) -> None:
        """Stage a recoverable change to the chief's ranking and log."""
        owner = self.validator
        result = self.result
        assert result is not None
        line = owner.report.format_row(
            result.display_step, result.metrics, step_width=owner.step_column_width
        )
        if self.path is not None:
            owner.store.publish(
                self.path, owner.topk_records, self.records, transaction
            )
            score = owner.report.format_score(result.selected_metric_value)
            line += f"# saved best checkpoint: {result.saved_best_path} ({score})\n"
        transaction.write_log(
            owner.full_val_file, owner._header + line, append=owner._append
        )

    def commit(self) -> None:
        """Adopt a result only after every publication at this step succeeded."""
        owner = self.validator
        owner._header = ""
        owner._append = True
        if self.path is None:
            return
        owner.topk_records = self.records
        owner.state_store.update(self.state)
        if owner.emit_best_save_log and self.result is not None:
            log.info(
                "Saved best model to %s with %s",
                self.result.saved_best_path,
                owner.report.format_score(self.result.selected_metric_value),
            )
