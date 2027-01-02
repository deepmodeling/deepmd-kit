# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate the original frames of each source against available observations."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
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
    Any,
    Literal,
)

import numpy as np

from deepmd.atomistic.frames import (
    FrameRequirements,
)
from deepmd.config.sources import (
    source_groups,
)
from deepmd.data.reading.dataset import (
    Dataset,
    open_dataset,
)
from deepmd.data.reading.paths import (
    system_files,
)
from deepmd.files.identity import (
    InputFile,
    check_output_paths,
)
from deepmd.files.log_file import (
    log_destinations,
)
from deepmd.infer.analysis.comparison import (
    Report,
    test_outputs,
)
from deepmd.infer.analysis.details import (
    Details,
)
from deepmd.infer.analysis.predictions import (
    interval_batch,
    predict_batch,
    prediction_batches,
)
from deepmd.infer.analysis.publication import (
    staged_results,
)
from deepmd.infer.analysis.references import (
    DataTask,
    bind_references,
)
from deepmd.infer.prediction.session import (
    Session,
    open_session,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )

    import torch

    from deepmd.atomistic.quantities import (
        ObservedValues,
    )
    from deepmd.data.reading.batch import (
        SampleBatch,
    )
    from deepmd.infer.analysis.comparison import (
        DatasetEvaluation,
    )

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
        paths, selected, _ = self._select(
            task=task, model_task=model_task, data_task=data_task
        )
        return paths, selected

    def _select(
        self,
        *,
        task: str | None,
        model_task: str | None,
        data_task: str | None,
    ) -> tuple[list[str], str | None, dict[str, Any]]:
        from deepmd.config.input import (
            read_json,
        )
        from deepmd.config.task_names import (
            resolve_task,
        )
        from deepmd.data.reading.paths import (
            process_systems,
        )
        from deepmd.dpmodel.assembly.sharing import (
            task_models,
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
        systems = []
        for index, group in enumerate(source_groups(params)):
            paths = process_systems(group["systems"], group.get("rglob_patterns"))
            if not paths:
                raise ValueError(f"No systems in {key}[{index}] of {self.path}.")
            systems.extend(paths)
        return systems, selected, config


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
    columns: Mapping[str, str],
    source: Path,
) -> Iterator[tuple[slice, tuple[str, ...]]]:
    """Make contiguous groups with identical physical output requirements."""
    n = len(batch.selection)
    assert batch.frames is not None
    required = []
    masks = []
    if session.deployed:
        periodic = batch.frames.cell is not None
        available_outputs = {
            name
            for entry in session._frame_entries()
            if (entry.boundary == "periodic") == periodic
            for name in entry.output_specs
        }
        if not available_outputs.intersection(outputs):
            frame = batch.selection.frame_indices[0]
            raise ValueError(f"No whole-frame prediction for {source}, frame {frame}.")
    for name in outputs:
        column = columns[name]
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
            ordinary = [
                name
                for name in outputs
                if name != "hessian"
                and (not session.deployed or name in available_outputs)
            ]
            if not ordinary:
                frame = batch.selection.frame_indices[start]
                raise ValueError(
                    f"No ordinary prediction for {source}, frame {frame} "
                    "without a Hessian observation."
                )
            request = (ordinary[0],)
        yield slice(start, int(stop)), request
        start = int(stop)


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
        data = None
        if isinstance(sources, DatasetSplit):
            protected.append(InputFile(sources.path))
            # Only a newly selected checkpoint branch has an independent
            # lookup in both directories. A borrowed session is already fixed.
            selection = session.selection
            paths, data_task, config = sources._select(
                task=session.task
                if borrowed or selection is None
                else selection.requested,
                model_task=session.task,
                data_task=data_task,
            )
            if config.get("model"):
                data = DataTask.from_config(config, data_task, str(sources.path))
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
        weighted = (
            session.output_kind == "ener"
            and "force" in outputs
            and "spin" not in session.input_specs
        )
        references = bind_references(
            session, outputs, dataset.paths, data, weighted_force=weighted
        )
        report = Report(session, data_task, symm_virial, references)
        batches = prediction_batches(
            session,
            dataset,
            FrameRequirements(session.input_specs),
            outputs,
            references=references,
            by_observation=True,
        )
        for index, group in groupby(
            batches, key=lambda batch: batch.selection.source_index
        ):
            path = dataset.paths[index]
            details = Details(prefix, index, path) if prefix else None
            _evaluate_source(session, group, outputs, path, atomic, details, report)
            report.finish_source(index, path, details)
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
            columns=report.references.names,
            source=path,
        ):
            interval = interval_batch(session, batch, request, rows, report.references)
            periodic = interval.frames.cell is not None
            for outputs_group in session._analysis_requests(request, periodic):
                part = predict_batch(
                    session, interval, outputs_group, path, references=report.references
                )
                report.record(part, interval, details)
            report.frames += len(interval.selection)
