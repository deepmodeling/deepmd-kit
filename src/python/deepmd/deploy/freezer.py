# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare, verify and atomically publish a selected model's inference programs."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)
from uuid import (
    uuid4,
)

from deepmd import (
    execution,
)
from deepmd.deploy.loader import (
    bind_entries,
)
from deepmd.deploy.package import (
    Entry,
    Manifest,
    TensorSpec,
    frame_inputs,
    open_package,
    write,
)
from deepmd.execution.runtime import (
    TORCH_VERSION,
    torch,
)
from deepmd.files import (
    InputFile,
    check_output_paths,
    staged_file_path,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.pretrained import (
    resolve_model_path,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from deepmd.execution.compilers import (
        Program,
    )


@dataclass(frozen=True, slots=True)
class SelectedSource:
    """A model and its formal task, retained independently of subsequent renames."""

    model: torch.nn.Module
    task: str | None = None
    file: InputFile | None = None


@dataclass(frozen=True, slots=True)
class Artifact:
    """A particular generation of a deployment file."""

    path: Path
    info: Manifest

    @property
    def identity(self) -> str:
        return self.info.identity


def select_source(
    source: str | Path | SelectedSource | torch.nn.Module, *, task: str | None = None
) -> SelectedSource:
    """Resolve a checkpoint once. Named checkpoints require explicit task selection."""
    if isinstance(source, torch.nn.Module):
        source = SelectedSource(source)
    if isinstance(source, SelectedSource):
        if task is not None and task != source.task:
            raise ValueError(f"Expected selected task {source.task!r}, got {task!r}")
        return source

    from deepmd.execution.bindings.factory import (
        restore_checkpoint_head,
    )

    path = Path(source)
    if path.is_dir():
        path /= "model.ckpt.pt"
    else:
        path = Path(resolve_model_path(source, suffixes=(".pt",)))
    if path.suffix != ".pt":
        raise ValueError(f"Freezing requires a .pt checkpoint, got {path}")
    file = InputFile(path)
    with torch.random.fork_rng(devices=[]):
        model, _, params = restore_checkpoint_head(
            str(file.path), task, require_head=True
        )
    return SelectedSource(model, params.get("task"), file)


def _entry(index: int, program: Program, columns: Mapping[str, str]) -> Entry:
    frames = program.frames
    reference = program.reference
    outputs = tuple(
        TensorSpec(
            name,
            str(value.dtype).removeprefix("torch."),
            reference.specs[name].axes,
            reference.specs[name].unit,
            f"valid:{name}" if reference.specs[name].row_axis is not None else None,
            columns.get(name),
        )
        for name, value in reference.items()
    )
    key = f"entry_{index}"
    return Entry(
        entry_id=key,
        device=frames.positions.device.type,
        boundary="periodic" if frames.pbc else "open",
        layout="padded",
        frame_count=0,
        atom_count=0,
        inputs=frame_inputs(
            str(frames.positions.dtype).removeprefix("torch."), periodic=frames.pbc
        ),
        outputs=outputs,
        program=f"data/deepmd/programs/{key}.pt2",
        size=len(program.data),
        torch_version=TORCH_VERSION.public,
    )


def _verify(
    artifact: Artifact, programs: list[Program], *, parameter_tolerance: float
) -> None:
    """Exercise every actual program, including lower-priority entries."""
    with open_package(artifact.path, expected=artifact.identity) as package:
        if package.info != artifact.info:
            raise ValueError("The deployment declaration changed during publication")
        for entry, program in zip(package.info.entries, programs, strict=True):
            reference = program.reference
            frames = program.frames
            evaluate = bind_entries(
                package, (entry,), tuple(reference), frames.positions.device
            )
            result = evaluate(frames)
            if result.specs != reference.specs:
                raise ValueError(f"Output definitions differ for {entry.entry_id}")
            for name, value in reference.items():
                torch.testing.assert_close(result.valid(name), reference.valid(name))
                tolerance = max(
                    parameter_tolerance, 1e-10 if value.dtype == torch.float64 else 1e-5
                )
                label = f"{entry.entry_id}: {name} ({reference.specs[name].unit})"
                torch.testing.assert_close(
                    result[name],
                    value,
                    atol=tolerance,
                    rtol=tolerance,
                    msg=lambda detail, label=label: f"{label}\n{detail}",
                )


def freeze(
    source: str | Path | SelectedSource | torch.nn.Module,
    destination: str | Path,
    *,
    task: str | None = None,
    entries: tuple[tuple[execution.Request, torch.device], ...] | None = None,
    accept: Callable[[Artifact], None] | None = None,
) -> Artifact:
    """Publish one task after loading and comparing each generated program.

    The caller must keep borrowed source weights stable during preparation.
    The optional acceptance callback inspects the staged file and raises on
    failure. The destination is replaced only after all checks succeed.
    """
    selected = select_source(source, task=task)
    path = Path(destination)
    if not path.suffix or path.suffix[1:].isdecimal():
        path = Path(f"{path}.pt2")
    if path.suffix != ".pt2":
        raise ValueError(f"Expected a .pt2 destination, got {path}")
    protected = [selected.file] if selected.file else []
    check_output_paths([path, *log_destinations()], protected)
    model = selected.model
    if entries is None:
        names = tuple(
            name
            for name in model.output_specs
            if name not in model.responses
            or model.responses[name].kind not in ("hessian", "hvp")
        )
        entries = ((execution.Request(outputs=names), torch.device("cpu")),)
    if not entries or len({target.type for _, target in entries}) != 1:
        raise ValueError("Specify one or more entries for a single device type")
    programs = []
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False):
        if isinstance(source, (SelectedSource, torch.nn.Module)):
            model = deepcopy(model)
        model.eval().requires_grad_(False)
        for request, target in entries:
            model.to(target)
            programs.extend(execution.build_entry(model, request, target))
    info = Manifest(
        identity=uuid4().hex,
        task=selected.task,
        type_map=tuple(model.get_type_map()),
        cutoff=model.get_rcut(),
        entries=tuple(
            _entry(i, p, model.reference_columns) for i, p in enumerate(programs)
        ),
    )
    with staged_file_path(path, filename="model.pt2") as staged:
        artifact = Artifact(Path(staged), info)
        write(artifact.path, info, tuple(p.data for p in programs))
        # Frame sums can be accumulated in double precision even when the
        # local readout and its derivatives use single-precision weights.
        single = any(p.dtype == torch.float32 for p in model.parameters())
        _verify(artifact, programs, parameter_tolerance=1e-5 if single else 1e-10)
        if accept is not None:
            accept(artifact)
        check_output_paths([path, *log_destinations()], protected)
    return Artifact(path, info)
