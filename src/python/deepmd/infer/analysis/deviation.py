# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare compatible potentials on the same trajectory in source order."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
)
from dataclasses import (
    replace,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.frames import (
    FrameRequirements,
)
from deepmd.metrics.deviation import (
    POTENTIAL_OUTPUTS,
    compare,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )
    from typing import (
        TextIO,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.atomistic.quantities import (
        ModelOutputs,
        ObservedValues,
    )
    from deepmd.data.reading.batch import (
        SampleBatch,
    )
    from deepmd.infer import (
        Session,
    )


def _requirements(sessions: Sequence[Session]) -> FrameRequirements:
    if not sessions:
        raise ValueError("Model deviation requires at least one member")
    conditions = {}
    for index, session in enumerate(sessions, 1):
        for name, spec in POTENTIAL_OUTPUTS.items():
            if session.output_specs.get(name) != spec:
                raise ValueError(f"Member {index} requires {name} with {spec}")
        request = session.prepare(outputs=tuple(POTENTIAL_OUTPUTS))
        for name, spec in request.frame_requirements.conditions.items():
            if name in conditions and conditions[name] != spec:
                raise ValueError(f"Member {index} has incompatible condition {name!r}")
            conditions[name] = spec
    return FrameRequirements(conditions=conditions)


def _predictions(
    sessions: Sequence[Session], frames: AtomicFrames
) -> Iterator[ModelOutputs]:
    for index, session in enumerate(sessions, 1):
        if frames.type_map is None and session.type_map != sessions[0].type_map:
            raise ValueError(f"Specify a source type map to align member {index}")
        inputs = frames
        if frames.conditions.keys() - session.input_specs.keys():
            inputs = replace(
                frames,
                conditions={
                    name: value
                    for name, value in frames.conditions.items()
                    if name in session.input_specs
                },
            )
        yield session.predict(inputs, outputs=tuple(POTENTIAL_OUTPUTS))


def model_deviation(
    sessions: Sequence[Session],
    frames: AtomicFrames,
    *,
    reference: Mapping[str, ObservedValues | np.ndarray | None] | None = None,
    relative: float | None = None,
    relative_v: float | None = None,
    atomic: bool = False,
    eligible_frames: np.ndarray | bool = True,
) -> ModelOutputs:
    """Compare energy models on the same configurations.

    Parameters
    ----------
    sessions : sequence of Session
        Borrowed potentials with compatible energy references and units.
    frames : AtomicFrames
        Configurations in source order. Supply a type map when member orders differ.
    reference : mapping, optional
        Measured total energy with shape (F,) and virial with shape (F, 3, 3)
        in eV, and forces with shape (F, S, 3) in eV/Å. Omitted measurements
        are invalid. Omitting the mapping selects the ensemble mean instead.
    relative, relative_v : float, optional
        Positive force and virial levels in eV/Å and eV/atom, respectively.
    atomic : bool, optional
        Include the individual spatial force deviations in source slot order.
    eligible_frames : bool or ndarray, optional
        Frame selection for reference errors only.

    Returns
    -------
    ModelOutputs
        Named deviations and validity masks. The virial deviation is the RMS
        Frobenius distance between per-atom tensors and their common center.
    """
    if reference is not None and (
        unknown := reference.keys() - POTENTIAL_OUTPUTS.keys()
    ):
        raise ValueError(f"Unknown deviation references {sorted(unknown)}")
    requirements = _requirements(sessions)
    unknown = frames.conditions.keys() - requirements.conditions.keys()
    if unknown:
        raise ValueError(f"Unknown model conditions {sorted(unknown)}")
    return _compare_frames(
        sessions,
        frames,
        reference=reference,
        eligible_frames=eligible_frames,
        relative=relative,
        relative_v=relative_v,
        atomic=atomic,
    )


def _compare_frames(
    sessions: Sequence[Session],
    frames: AtomicFrames,
    *,
    reference: Mapping[str, ObservedValues | np.ndarray | None] | None,
    eligible_frames: np.ndarray | bool,
    relative: float | None,
    relative_v: float | None,
    atomic: bool,
) -> ModelOutputs:
    """Compare one window using the ensemble validated before reading frames."""
    real = frames.atom_types >= 0
    if frames.slot_offsets is None:
        real = np.broadcast_to(real, (frames.nframes, frames.positions.shape[-2]))
    return compare(
        _predictions(sessions, frames),
        real,
        slot_offsets=frames.slot_offsets,
        reference=reference,
        eligible_frames=eligible_frames,
        relative=relative,
        relative_v=relative_v,
        atomic=atomic,
    )


def _write_rows(
    report: TextIO,
    batch: SampleBatch,
    result: ModelOutputs,
    frequency: int,
) -> None:
    frame_columns = [
        value for name, value in result.items() if not result.specs[name].axes
    ]
    sites = next(
        (value for name, value in result.items() if result.specs[name].axes), None
    )
    for i, frame in enumerate(batch.selection.frame_indices):
        values = (column[i] for column in frame_columns)
        if sites is not None:
            width = (
                None
                if batch.source_slot_counts is None
                else batch.source_slot_counts[i]
            )
            values = chain(values, sites[i, :width])
        print(int(frame) * frequency, *(f"{v:.12e}" for v in values), file=report)


def _write_defaults(
    report: TextIO,
    batch: SampleBatch,
    differences: Mapping[str, tuple[tuple[float, ...] | None, ...]],
) -> None:
    """Identify only original frames where the members supplied different values."""
    for name, values in differences.items():
        observed = batch.frames.conditions.get(name)
        indices = np.asarray(batch.selection.frame_indices)
        if observed is not None:
            if observed.frame_present is None:
                continue
            indices = indices[~observed.frame_present]
        if not len(indices):
            continue
        runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
        ranges = ",".join(f"{run[0]}:{run[-1] + 1}" for run in runs)
        print(f"# defaults {name}={values!r} frames={ranges}", file=report)


def _check_header(path: Path, header: str) -> None:
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("rb") as existing:
        expected = header.encode("utf-8")
        if existing.read(len(expected)) != expected:
            raise ValueError(f"Incompatible deviation header in {path}")
        existing.seek(-1, 2)
        if existing.read(1) != b"\n":
            raise ValueError(f"Incomplete deviation row in {path}")


def write_model_deviation(
    models: Sequence[str | Path | Session],
    systems: Sequence[str | Path],
    output: str | Path = "model_devi.out",
    *,
    frequency: int = 1,
    real_error: bool = False,
    atomic: bool = False,
    relative: float | None = None,
    relative_v: float | None = None,
) -> None:
    """Append one block per trajectory after all members and sources succeed.

    Each block starts at step zero. The frequency is the positive step
    interval between consecutive input frames. Missing reference labels and
    invalid force slots are written as NaN. Open sessions remain borrowed.
    """
    from deepmd.data import (
        open_dataset,
    )
    from deepmd.data.reading.windows import (
        windows,
    )
    from deepmd.infer import (
        Session,
        open_session,
    )
    from deepmd.infer.analysis.publication import (
        staged_results,
    )

    if (
        isinstance(frequency, bool)
        or not isinstance(frequency, (int, np.integer))
        or frequency <= 0
    ):
        raise ValueError(f"frequency must be a positive integer, got {frequency}")
    target = Path(output)
    with ExitStack() as publication, ExitStack() as stack:
        sessions = [
            model
            if isinstance(model, Session)
            else stack.enter_context(open_session(model))
            for model in models
        ]
        requirements = _requirements(sessions)
        defaults = [session.default_values for session in sessions]
        differences = {}
        for name in requirements.conditions:
            values = tuple(member.get(name) for member in defaults)
            if len(set(values)) > 1:
                differences[name] = values
        dataset = stack.enter_context(open_dataset(systems))
        reader = dataset.reader(
            type_map=sessions[0].type_map
            if all(s.type_map == sessions[0].type_map for s in sessions)
            else None,
            frames=requirements,
            columns=POTENTIAL_OUTPUTS if real_error else {},
        )
        inputs = [s.source_file for s in sessions if s.source_file is not None]
        directory = publication.enter_context(
            staged_results(
                target.parent, inputs, [target], systems=dataset.paths, append=True
            )
        )
        report = stack.enter_context(
            (directory / target.name).open("w", encoding="utf-8", newline="\n")
        )
        comparable = np.zeros(len(dataset.paths), dtype=bool)
        previous = None
        for batch in windows(dataset.index, reader):
            source = batch.selection.source_index
            result = _compare_frames(
                sessions,
                batch.frames,
                reference=batch.columns if real_error else None,
                eligible_frames=batch.eligible_frames,
                relative=relative,
                relative_v=relative_v,
                atomic=atomic,
            )
            if previous != source:
                fields = [f"{name}[{spec.unit}]" for name, spec in result.specs.items()]
                center = "reference" if real_error else "mean"
                header = (
                    f"# members={len(sessions)} center={center} relative={relative} "
                    f"relative_v={relative_v} virial=frobenius/atom\n"
                    f"# step {' '.join(fields)}\n"
                )
                if previous is None:
                    _check_header(target, header)
                report.write(header)
                print(
                    f"# source={source} path={str(dataset.paths[source])!r}",
                    file=report,
                )
                for i, session in enumerate(sessions, 1):
                    model = session.source_file
                    print(
                        f"# member={i} task={session.task!r} "
                        f"path={str(model.path) if model else None!r}",
                        file=report,
                    )
                previous = source
            _write_defaults(report, batch, differences)
            _write_rows(report, batch, result, frequency)
            if real_error and not comparable[source]:
                comparable[source] = any(result.valid(key).any() for key in result)
        if real_error and not comparable.all():
            path = dataset.paths[np.flatnonzero(~comparable)[0]]
            raise ValueError(f"--real_error requires comparable labels in {path}")
