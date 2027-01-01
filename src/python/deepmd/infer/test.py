# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate selected sources in their original frame and atom order."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
    replace,
)
from functools import (
    partial,
)
from itertools import (
    groupby,
)
from os import (
    PathLike,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

import numpy as np

from deepmd.data.batch import (
    SampleBatch,
)
from deepmd.data.dataset import (
    Dataset,
    open_dataset,
)
from deepmd.data.paths import (
    system_files,
)
from deepmd.files import (
    InputFile,
    check_output_paths,
)
from deepmd.infer.batching import (
    windows,
)
from deepmd.infer.comparison import (
    DatasetEvaluation,
    Report,
    test_outputs,
)
from deepmd.infer.details import (
    Details,
)
from deepmd.infer.publication import (
    staged_results,
)
from deepmd.infer.session import (
    Session,
    open_session,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.metrics.errors import (
    comparable,
)
from deepmd.quantities import (
    VIRIAL,
    ObservedValues,
    QuantitySpec,
)
from deepmd.structures import (
    FrameRequirements,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )

    import torch

    from deepmd.data.batch import (
        FrameSelection,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )

__all__ = ["DatasetSplit", "evaluate_dataset", "iter_predictions"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSplit:
    """A training or validation source declaration in a training JSON file.

    Data paths are relative to the launch directory, including when the JSON
    file is elsewhere. Sampling options do not change the selected sources.
    """

    path: str | PathLike[str]
    section: Literal["training", "validation"]

    def resolve(
        self,
        *,
        task: str | None,
        model_task: str | None,
        data_task: str | None,
    ) -> tuple[list[str], str | None]:
        """Select data independently, then check the canonical task names."""
        from deepmd.config.multi_task import (
            task_models,
        )
        from deepmd.data.paths import (
            process_systems,
        )
        from deepmd.options import (
            read_json,
            resolve_task,
        )

        if self.section not in ("training", "validation"):
            raise ValueError(f"Expected training or validation, got {self.section!r}.")
        config = read_json(self.path)
        training = config.get("training", {})
        selected = None
        if "data_dict" in training:
            branches = task_models(config["model"])
            requested = data_task if data_task is not None else task
            selected = resolve_task(branches, requested).name
            if data_task is None and model_task is not None and selected != model_task:
                raise ValueError(
                    f"Task {requested or 'Default'!r} selects {model_task!r} in "
                    f"the model and {selected!r} in {self.path}. "
                    "Specify --data-task to select data independently."
                )
            training = training["data_dict"].get(selected, {})
        elif data_task is not None:
            raise ValueError("--data-task requires a named data configuration.")

        key = f"{self.section}_data"
        params = training.get(key)
        if params is None:
            name = f" for task {selected!r}" if selected is not None else ""
            raise ValueError(f"No {key} configuration{name} in {self.path}.")
        groups = params if isinstance(params, list) else [params]
        systems = []
        for index, group in enumerate(groups):
            if not isinstance(group, dict) or "systems" not in group:
                raise ValueError(f"Missing {key}[{index}].systems in {self.path}.")
            paths = process_systems(group["systems"], group.get("rglob_patterns"))
            if not paths:
                raise ValueError(f"No systems in {key}[{index}] of {self.path}.")
            systems.extend(paths)
        return systems, selected


@dataclass(frozen=True, slots=True)
class PredictionBatch:
    """Predictions and optional observations aligned in original frame order."""

    selection: FrameSelection
    result: ModelOutputs
    references: Mapping[str, ObservedValues | None]
    eligible_frames: bool | np.ndarray
    periodic: bool

    def eligible(self, name: str) -> bool | np.ndarray:
        """Virial comparisons require a periodic cell."""
        if not self.periodic and name == "virial" and self.result.specs[name] == VIRIAL:
            return False
        return self.eligible_frames

    def comparable(self, name: str) -> np.ndarray:
        """Select observed positions on eligible frames where the output is valid."""
        return comparable(
            self.result, name, self.references.get(name), self.eligible(name)
        )


def _batches(
    session: Session,
    dataset: Dataset,
    requirements: FrameRequirements,
    outputs: Sequence[str],
    *,
    references: bool,
    weighted_force: bool = False,
) -> Iterator[SampleBatch]:
    """Resolve aliases against the full declaration before selecting columns."""
    columns = {}
    selected = []
    compact = {}
    if references:
        for name, column in session.reference_columns.items():
            spec = session.output_specs[name]
            columns[column] = spec
            if name in outputs:
                selected.append(column)
                if (
                    spec.row_axis == 0
                    and spec.axes[0] == "atom"
                    and session.output_kind in ("dipole", "polar")
                ):
                    compact[column] = session.selected_types or None
        if weighted_force:
            columns["atom_pref"] = QuantitySpec(("atom",))
            selected.append("atom_pref")
    # Retain source slots and point counts when widths change in a window.
    if (
        any("point" in field.axes for field in requirements.conditions.values())
        or any("point" in session.output_specs[name].axes for name in outputs)
        or any(np.ndim(source.slot_counts) for source in dataset.index)
    ):
        requirements = replace(requirements, layout="packed")
    read = dataset.reader(
        type_map=session.type_map,
        frames=requirements,
        columns=columns,
        selected_types=compact,
    )
    if len(selected) != len(columns):
        read = partial(read, columns=selected)
    matrix = any(session.output_specs[name].axes.count("atom") == 2 for name in outputs)
    yield from windows(dataset.index, read, hessian=matrix)


def _observed_frames(
    values: ObservedValues | None, offsets: np.ndarray | None
) -> bool | np.ndarray:
    """Return frame availability without interpreting measured zeros."""
    if values is None:
        return False
    if isinstance(values.values, tuple):
        return np.array([v is not None for v in values.values], dtype=bool)
    if values.frame_present is not None:
        return values.frame_present
    rows = values.row_present
    if rows is None:
        return True
    if offsets is None:
        return np.any(rows, axis=1)
    counts = np.r_[0, np.cumsum(rows)]
    return np.diff(counts[offsets]) > 0


def _requests(
    session: Session,
    batch: SampleBatch,
    outputs: tuple[str, ...],
    *,
    atomic: bool,
    details: bool,
    source: Path,
) -> Iterator[tuple[slice, tuple[str, ...]]]:
    """Make contiguous groups with identical physical output requirements."""
    n = len(batch.selection)
    assert batch.frames is not None
    required = []
    masks = []
    for name in outputs:
        column = session.reference_columns[name]
        spec = session.output_specs[name]
        offsets = (
            batch.frames.point_offsets
            if "point" in spec.axes
            else batch.frames.slot_offsets
        )
        available = _observed_frames(batch.columns[column], offsets)
        if (
            atomic
            and spec.row_axis == 0
            and spec.axes[0] == "atom"
            and (session.output_kind != "ener" or name == "atom_energy")
            and not np.all(available)
        ):
            missing = int(np.flatnonzero(~np.asarray(available))[0])
            frame = batch.selection.frame_indices[missing]
            raise ValueError(f"Missing required {column} in {source}, frame {frame}.")
        if session.output_kind != "ener":
            continue
        if name == "hessian":
            use = available & batch.eligible_frames
        else:
            use = (
                details
                or name == "atom_energy"
                or (
                    available
                    & batch.eligible_frames
                    & (name != "virial" or batch.frames.cell is not None)
                )
            )
        required.append(name)
        masks.append(np.broadcast_to(use, (n,)))
    if not required:
        yield slice(0, n), outputs
        return

    changes = np.zeros(n - 1, dtype=bool)
    for mask in masks:
        changes |= mask[1:] != mask[:-1]
    start = 0
    for stop in (*np.flatnonzero(changes) + 1, n):
        request = tuple(
            name for name, mask in zip(required, masks, strict=True) if mask[start]
        )
        # A frame without observations still requires a physical prediction.
        if not request:
            request = ("energy",) if "energy" in outputs else (outputs[0],)
        yield slice(start, int(stop)), request
        start = int(stop)


def _source_slice(
    values: ObservedValues | None,
    rows: slice,
    offsets: np.ndarray | None,
    row_axis: int | None = None,
) -> ObservedValues | None:
    if values is None:
        return None
    region = rows if offsets is None else slice(offsets[rows.start], offsets[rows.stop])
    return ObservedValues(
        values.values[(slice(None),) * row_axis + (region,)]
        if offsets is not None and row_axis
        else values.values[region],
        frame_present=None
        if values.frame_present is None
        else values.frame_present[rows],
        row_present=None if values.row_present is None else values.row_present[region],
    )


def _check_values(
    values: np.ndarray | tuple[np.ndarray | None, ...],
    valid: np.ndarray,
    part: PredictionBatch,
    name: str,
    source: Path,
    role: str,
) -> None:
    """Locate a nonfinite value only on the applicable physical rows."""
    offsets = part.result.row_offsets(name)
    if isinstance(values, tuple):
        for i, block in enumerate(values):
            if valid[i] and block is not None and not np.isfinite(block).all():
                break
        else:
            return
    else:
        finite = np.isfinite(values)
        if finite.all():
            return
        row = part.result.specs[name].row_axis
        if row:
            finite = np.moveaxis(finite, row + valid.ndim - 1, valid.ndim - 1)
        present = np.all(finite.reshape((*valid.shape, -1)), axis=-1)
        bad = np.flatnonzero((valid & ~present).reshape(valid.shape[0], -1).any(axis=1))
        if not len(bad):
            return
        i = int(bad[0])
        if offsets is not None:
            i = int(np.searchsorted(offsets, i, side="right") - 1)
    frame = part.selection.frame_indices[i]
    raise ValueError(f"Non-finite {role} for {name} in {source}, frame {frame}.")


def _interval(
    session: Session, batch: SampleBatch, outputs: Sequence[str], rows: slice
) -> SampleBatch:
    """Slice geometry and observed columns along the same physical frame interval."""
    if rows.start == 0 and rows.stop == len(batch.selection):
        return batch
    frames = batch.frames
    assert frames is not None
    columns = {}
    offsets = {"atom": frames.slot_offsets, "point": frames.point_offsets}
    for name in outputs:
        key = session.reference_columns[name]
        spec = session.output_specs[name]
        axis = spec.axes[spec.row_axis] if spec.row_axis is not None else None
        columns[key] = _source_slice(
            batch.columns[key], rows, offsets.get(axis), spec.row_axis
        )
    if "atom_pref" in batch.columns:
        columns["atom_pref"] = _source_slice(
            batch.columns["atom_pref"], rows, frames.slot_offsets
        )
    eligible = batch.eligible_frames
    return SampleBatch(
        batch.selection.take(rows),
        frames.take(rows, conditions=session.input_specs),
        columns,
        eligible if isinstance(eligible, bool) else eligible[rows],
    )


def _predict(
    session: Session,
    batch: SampleBatch,
    outputs: Sequence[str],
    source: Path,
    *,
    references: bool,
) -> PredictionBatch:
    """Predict one interval and match observations by their declared source names."""
    assert batch.frames is not None
    result = session.predict(batch.frames, outputs=outputs)
    observations = (
        {
            name: batch.columns.get(session.reference_columns.get(name))
            for name in result
        }
        if references
        else {}
    )
    part = PredictionBatch(
        batch.selection,
        result,
        observations,
        batch.eligible_frames,
        periodic=batch.frames.cell is not None,
    )
    for name, values in result.items():
        _check_values(values, result.valid(name), part, name, source, "prediction")
        reference = observations.get(name)
        if reference is not None:
            _check_values(
                reference.values, part.comparable(name), part, name, source, "reference"
            )
    return part


def iter_predictions(
    session: Session,
    dataset: Dataset,
    *,
    outputs: Sequence[str],
    references: bool = False,
) -> Iterator[PredictionBatch]:
    """Predict a sequence of named quantities over the original source frames.

    Parameters
    ----------
    session : Session
        Open session supplying the selected task and element order.
    dataset : Dataset
        Open dataset in source order. Both resources remain caller-owned.
    outputs : sequence of str
        Physical quantities requested jointly for every frame.
    references : bool, default: False
        Read matching observations in the same pass. Entirely missing labels
        have value ``None`` in the returned reference mapping.

    Yields
    ------
    PredictionBatch
        Frame selection, named NumPy predictions and optional references.
        The arrays remain valid after advancing the iterator.
    """
    evaluate = session.prepare(outputs=outputs)
    for batch in _batches(
        session, dataset, evaluate.frame_requirements, outputs, references=references
    ):
        path = dataset.paths[batch.selection.source_index]
        yield _predict(session, batch, outputs, path, references=references)


def evaluate_dataset(
    model: Session | str | PathLike[str] | torch.nn.Module,
    sources: Dataset | DatasetSplit | str | PathLike[str] | Sequence[str | Path],
    *,
    task: str | None = None,
    data_task: str | None = None,
    device: str | torch.device | None = None,
    atomic: bool = False,
    symm_virial: bool = False,
    detail_file: str | PathLike[str] | None = None,
) -> DatasetEvaluation:
    """Evaluate all original frames, ignoring training repetitions and filters.

    Parameters
    ----------
    model : Session, path or torch.nn.Module
        An open session, a checkpoint, a deployment or a live model.
    sources : Dataset, DatasetSplit, path or sequence of paths
        NPY systems, LMDB databases, a text file listing systems, an open
        dataset or a section of a training JSON. Relative paths refer to the
        launch directory. Repeated entries count separately.
    task : str, optional
        Model task name or alias. Named data use the same request by default.
    data_task : str, optional
        Select data independently of the model task for a named dataset split.
    device : str or torch.device, optional
        Device to use when opening a model.
    atomic : bool, default: False
        Compare per-atom observations, where supported.
    symm_virial : bool, default: False
        Compare symmetric parts of virials and stresses.
    detail_file : str or PathLike, optional
        Complete prefix for the reference and prediction files.

    Returns
    -------
    DatasetEvaluation
        Canonical tasks, per-source records and pooled errors with effective
        denominators and units. Borrowed sessions and datasets remain open.
    """
    if data_task is not None and not isinstance(sources, DatasetSplit):
        raise ValueError("--data-task requires --train-data or --valid-data.")
    borrowed = isinstance(model, Session)
    if borrowed and (task is not None or device is not None):
        raise ValueError("Select task and device when opening the session.")
    launch = Path.cwd()
    with ExitStack() as publication, ExitStack() as resources:
        session = (
            model
            if borrowed
            else resources.enter_context(open_session(model, task=task, device=device))
        )
        protected = [session.source_file] if session.source_file else []
        if isinstance(sources, DatasetSplit):
            protected.append(InputFile(sources.path))
            # Only a newly selected checkpoint branch has an independent
            # lookup in both directories. A borrowed session is already fixed.
            selection = session.selection
            paths, data_task = sources.resolve(
                task=session.task
                if borrowed or selection is None
                else selection.requested,
                model_task=session.task,
                data_task=data_task,
            )
            dataset = resources.enter_context(Dataset(tuple(launch / p for p in paths)))
        elif isinstance(sources, Dataset):
            dataset = sources
        else:
            if isinstance(sources, (str, PathLike)) and Path(sources).is_file():
                protected.append(InputFile(sources))
            dataset = resources.enter_context(open_dataset(sources, base=launch))

        if logs := log_destinations():
            check_output_paths(
                logs, [*protected, *system_files(dataset.paths, outputs=logs)]
            )
        if session.task is not None:
            log.info("Model task: %s", session.task)
        if data_task is not None:
            log.info("Data task: %s", data_task)
        outputs = test_outputs(session, atomic=atomic, symm_virial=symm_virial)
        if detail_file is not None:
            prefix = Path(detail_file)
            if not prefix.name:
                raise ValueError("Expected a detail filename prefix.")
            directory = publication.enter_context(
                staged_results(prefix.parent, protected, systems=dataset.paths)
            )
            prefix = directory / prefix.name
        else:
            prefix = None
        report = Report(session, data_task, symm_virial)
        weighted = (
            session.output_kind == "ener"
            and "force" in outputs
            and "force_mag" not in outputs
        )
        batches = _batches(
            session,
            dataset,
            FrameRequirements(session.input_specs),
            outputs,
            references=True,
            weighted_force=weighted,
        )
        for index, group in groupby(
            batches, key=lambda batch: batch.selection.source_index
        ):
            path = dataset.paths[index]
            details = Details(prefix, index, path) if prefix else None
            _evaluate_source(session, group, outputs, path, atomic, details, report)
            report.finish_source(index, path)
        return report.result()


def _evaluate_source(
    session: Session,
    batches: Iterator[SampleBatch],
    outputs: tuple[str, ...],
    path: Path,
    atomic: bool,
    details: Details | None,
    report: Report,
) -> None:
    """Read one source sequentially and split only at changes in required outputs."""
    for batch in batches:
        for rows, request in _requests(
            session,
            batch,
            outputs,
            atomic=atomic,
            details=details is not None,
            source=path,
        ):
            interval = _interval(session, batch, request, rows)
            part = _predict(session, interval, request, path, references=True)
            report.record(part, interval, details)
