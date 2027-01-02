# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full validation during training and retention of the best checkpoints."""

from __future__ import (
    annotations,
)

import hashlib
import json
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

from deepmd.metrics.reduction import (
    WeightedMetrics,
)
from deepmd.train.progress.sampling import (
    preserve_training_streams,
)
from deepmd.train.progress.storage import (
    BEST_CKPT_PREFIX,
    BestCheckpointRecord,
    BestCheckpointStore,
)
from deepmd.train.reporting.metrics import (
    metric_values,
)
from deepmd.train.session.parallel import (
    rank_operation,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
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
    from deepmd.train.progress.storage import (
        CheckpointTransaction,
    )
    from deepmd.train.reporting.validation_log import (
        ValidationReport,
    )

log = logging.getLogger(__name__)


TOPK_RECORDS_INFO_KEY = "full_validation_topk_records"
BEST_METRIC_NAME_INFO_KEY = "full_validation_metric"
RANKING_ID_INFO_KEY = "full_validation_ranking_id"


def validation_ranking_id(
    report: ValidationReport,
    sources: tuple[str, ...] = (),
    *,
    snapshot: str | None = None,
    energy_coefficients: bool = False,
    included_types: set[int] | None = None,
    interface_dtype: str | None = None,
    amp_infer: bool = False,
    matmul_precision: str = "highest",
) -> str:
    """Identify comparable scores without storing local dataset paths.

    The selected systems and their multiplicities define a full pass.
    Reader batch sizes, sampling weights and display intervals do not.
    """
    identity: dict[str, Any] = {
        "sources": sorted(str(Path(name).resolve()) for name in sources),
        "snapshot": snapshot,
        "metric": report.metric_name,
        "quantity": report.metric_key,
        "unit": (report.selected.unit, report.selected.scale),
        "symm_virial": report.symm_virial,
        "interface_dtype": interface_dtype,
        "amp_infer": amp_infer,
        "matmul_precision": matmul_precision,
        "energy_coefficients": energy_coefficients,
        "included_types": sorted(included_types)
        if included_types is not None
        else None,
    }
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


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


class FullValidator[Batch]:
    """Compare one set of weights and maintain its independent ranking."""

    def __init__(
        self,
        *,
        report: ValidationReport,
        state_store: dict[str, Any],
        num_steps: int,
        rank: int,
        restart_training: bool,
        batches: Iterable[Batch],
        compare: Callable[[Batch], Mapping[str, MetricTotal]],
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
        self.compare = compare
        self.report = report
        self.state_store = state_store
        self.rank = rank
        self.emit_best_save_log = emit_best_save_log

        self.validation_freq = int(validation_freq)
        self.save_best = bool(save_best)
        self.max_best_ckpt = int(max_best_ckpt)
        self.metric_name = report.metric_name
        self.metric_key = report.metric_key
        self.ranking_id = (
            validation_ranking_id(report) if ranking_id is None else ranking_id
        )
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
        with rank_operation("install the restored validation ranking"):
            self.topk_records = restored.records
            # A ranking supersedes the recorded one only on its first publication.
            if self._resume_ranking:
                self.state_store.update(self._ranking_state(self.topk_records))

    def should_run(self, display_step: int) -> bool:
        """Check whether the current step should trigger full validation."""
        if display_step <= 0 or display_step < self.start_step:
            return False
        return (display_step - self.start_step) % self.validation_freq == 0

    def select(
        self,
        display_step: int,
        workspace: ExitStack,
        totals: WeightedMetrics,
        selection: ValidationStage,
    ) -> FullValidationResult:
        """Prepare a candidate without changing the published ranking."""
        result = self._result(display_step, totals)
        if self.save_best:
            self._select_checkpoint(result, selection, workspace)
        if selection.path is None:
            return result
        return replace(
            result, saved_best_path=str(self.store.directory / selection.path.name)
        )

    def _result(
        self, display_step: int, totals: WeightedMetrics
    ) -> FullValidationResult:
        """Rank a model only by a finite score from observed validation labels."""
        metrics = metric_values(
            {key: pair for key, pair in totals.result().items() if pair[1]},
            step=display_step,
            phase="full validation",
        )
        if self.metric_key not in metrics:
            raise RuntimeError(
                "The selected full validation metric is unavailable on the "
                f"validation dataset: {self.metric_name.upper()}."
            )
        return FullValidationResult(
            display_step=display_step,
            metrics=metrics,
            selected_metric_key=self.metric_key,
            selected_metric_value=metrics[self.metric_key],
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


def _validation_totals[Batch](
    validators: tuple[FullValidator[Batch], ...],
) -> dict[FullValidator[Batch], WeightedMetrics]:
    """Read a common window once before any evaluator advances the stream."""
    batches = validators[0].batches
    if any(validator.batches is not batches for validator in validators):
        raise ValueError("Joint validation requires a common data selection.")
    totals = {validator: WeightedMetrics() for validator in validators}
    with preserve_training_streams({}):
        for batch in batches:
            for validator, metrics in totals.items():
                metrics.merge(validator.compare(batch))
    return totals


def propose_validations[Batch](
    validators: tuple[FullValidator[Batch], ...], step: int, workspace: ExitStack
) -> dict[FullValidator[Batch], ValidationProposal]:
    """Exchange each proposed ranking once, including any shared read failure."""
    reports = {}
    totals = None
    for validator in validators:
        result = None
        with validator.stage(f"during evaluation at batch {step}") as selection:
            if validator.rank == 0:
                if totals is None:
                    totals = _validation_totals(validators)
                result = validator.select(step, workspace, totals[validator], selection)
        reports[validator] = ValidationProposal(
            validator, result, selection.path, selection.records
        )
    return reports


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
