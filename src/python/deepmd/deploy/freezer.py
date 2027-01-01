# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare, verify and atomically publish a selected model's inference programs."""

from __future__ import (
    annotations,
)

import logging
import os
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)
from uuid import (
    uuid4,
)

from deepmd import (
    checkpoint,
    execution,
)
from deepmd.citation import (
    model_citation_keys,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.deploy.loader import (
    bind_entries,
)
from deepmd.deploy.package import (
    Constant,
    Entry,
    Manifest,
    TensorSpec,
    frame_inputs,
    open_package,
    write,
)
from deepmd.device import (
    parameter_placement,
    resolve_device,
)
from deepmd.dpmodel.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.dpmodel.conditions import (
    frame_default_values,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.expert_merge import (
    has_expert_router,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.execution.runtime import (
    TORCH_VERSION,
    torch,
)
from deepmd.execution.runtime.target import (
    kernel_target,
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
        Sequence,
    )

    from deepmd.execution.compilers import (
        Program,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )
    from deepmd.structures import (
        AtomicFrames,
    )

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SelectedSource:
    """A model and its formal task, retained independently of subsequent renames."""

    model: torch.nn.Module
    task: str | None = None
    file: InputFile | None = None
    citations: tuple[str, ...] = ()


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
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            path /= "model.ckpt.pt"
        else:
            path = Path(resolve_model_path(source, suffixes=(".pt",)))
        archive = checkpoint.read(path)
        name = archive.tasks.resolve(task, require_explicit=True)
        with (
            torch.random.fork_rng(devices=[]),
            parameter_placement(torch.device("cpu")),
        ):
            source = archive.restore(name).eval()
        task = name
    if isinstance(source, torch.nn.Module):
        definition = getattr(source, "definition", {})
        source = SelectedSource(
            source,
            definition.get("task"),
            file=getattr(source, "source_file", None),
            citations=tuple(model_citation_keys(definition)),
        )
    if task is not None and task != source.task:
        raise ValueError(f"Expected selected task {source.task!r}, got {task!r}")
    return source


def _conditions(model: torch.nn.Module, program: Program) -> tuple[TensorSpec, ...]:
    conditions = []
    for name, observed in program.frames.conditions.items():
        if name == "first_atom_type":
            conditions.append(TensorSpec(name, "int64", (1,), "1"))
            continue
        spec = model.input_specs[name]
        fixed = None
        ranges = None
        default = None
        unit = spec.unit
        if name == "charge_spin":
            fixed = program.fixed_charge_spin
            ranges = CHARGE_STATE_TABLE_RANGES
            unit = "1"
            if fixed is None:
                default = frame_default_values(model.get_default_chg_spin())
        elif name == "fparam":
            default = frame_default_values(model.get_default_fparam())
        conditions.append(
            TensorSpec(
                name,
                str(observed.values.dtype).removeprefix("torch."),
                spec.axes,
                unit,
                default_values=tuple(default) if default is not None else None,
                fixed_values=fixed,
                index_ranges=ranges,
            )
        )
    return tuple(conditions)


def _entry(
    index: int,
    program: Program,
    model: torch.nn.Module,
    constant: Callable[[torch.Tensor], Constant],
) -> Entry:
    frames = program.frames
    reference = program.reference
    outputs = tuple(
        TensorSpec(
            name,
            str(value.dtype).removeprefix("torch."),
            reference.specs[name].axes,
            reference.specs[name].unit,
            f"valid:{name}" if reference.validity_mask(name) is not None else None,
            model.reference_columns.get(name),
            f"contributors:{name}"
            if reference.contributions(name) is not None
            else None,
        )
        for name, value in reference.items()
    )
    key = f"entry_{index}"
    domain = program.exchange is not None
    return Entry(
        entry_id=key,
        device=frames.positions.device.type,
        boundary="periodic" if frames.pbc else "open",
        layout="domain" if domain else "candidates" if program.neighbors else "padded",
        exchange=program.exchange,
        edge_count=0 if program.neighbors else None,
        frame_count=1 if domain else 0,
        atom_count=0,
        inputs=frame_inputs(
            str(frames.positions.dtype).removeprefix("torch."),
            periodic=frames.pbc,
            candidates=bool(program.neighbors),
            stable_ids=len(program.neighbors) == 4,
        )
        + _conditions(model, program),
        outputs=outputs,
        program=f"data/deepmd/programs/{key}.pt2" if program.data else None,
        size=len(program.data) if program.data else 0,
        operators=program.operators or None,
        constants=tuple(map(constant, program.constants)) or None,
        torch_version=TORCH_VERSION.public,
        min_frame_size=program.min_frame_size,
        max_frame_size=program.max_frame_size,
    )


def _check_outputs(
    result: ModelOutputs,
    reference: ModelOutputs,
    label: str,
    tolerance: float,
    single_precision: frozenset[str] = frozenset(),
) -> None:
    if result.specs != reference.specs:
        raise ValueError(f"Output definitions differ for {label}")
    for name, value in reference.items():
        torch.testing.assert_close(result.valid(name), reference.valid(name))
        torch.testing.assert_close(
            result.contributions(name), reference.contributions(name)
        )
        bound = max(tolerance, 1e-10 if value.dtype == torch.float64 else 1e-5)
        if name in single_precision:
            bound = max(bound, torch.finfo(torch.float32).eps)
        description = f"{label}: {name} ({reference.specs[name].unit})"
        torch.testing.assert_close(
            result[name],
            value,
            atol=bound,
            rtol=bound,
            msg=lambda detail, description=description: f"{description}\n{detail}",
        )


class _CompleteDomain:
    """A single participating domain with every physical atom locally owned."""

    def __init__(self, count: int) -> None:
        self.count = count

    def read_rows(self, owned: torch.Tensor) -> torch.Tensor:
        if owned.shape[0] != self.count:
            raise ValueError("A domain transfer included nonphysical reference rows")
        return owned[:0]

    def add_to_owners(self, copies: torch.Tensor) -> torch.Tensor:
        if copies.shape[0]:
            raise ValueError("Unexpected copies in a complete domain")
        return copies.new_zeros((self.count, copies.shape[1]))

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        return share


def _verify(artifact: Artifact, programs: list[Program], tolerance: float) -> None:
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
            neighbors = {
                slot.name: value
                for slot, value in zip(
                    entry.neighbor_inputs, program.neighbors, strict=True
                )
            }
            if entry.layout == "domain":
                neighbors["partition"] = _CompleteDomain(frames.positions.shape[1])
            _check_outputs(
                evaluate(frames, **neighbors),
                reference,
                entry.entry_id,
                tolerance,
                program.single_precision,
            )


def _examples(
    model: torch.nn.Module,
    entries: tuple[tuple[execution.Request, execution.Target], ...],
) -> list[tuple[execution.Request, AtomicFrames, ModelOutputs]]:
    from deepmd.execution.compilers import (
        verification_frames,
    )

    checks = []
    for request, target in entries:
        evaluate = execution.bind(
            model.to(target.device), request, execution.Target(target.device)
        )
        for periodic in evaluate.computation.boundaries:
            frames = verification_frames(evaluate, periodic=periodic)
            checks.append((request, frames, evaluate(frames)))
    return checks


def _periodic_methods(
    model: torch.nn.Module, periodic: Literal["source", "pme"]
) -> tuple[dict[str, Any], ...]:
    """Keep each saved reciprocal sum unless the caller requests a mesh."""
    if periodic not in ("source", "pme"):
        raise ValueError(f"Unknown periodic method {periodic!r}")
    methods = []
    for module in model.modules():
        if not getattr(module, "periodic", False) or not hasattr(
            module, "use_mesh_evaluation"
        ):
            continue
        source = module.k_grid_mode
        if periodic == "pme" or source == "pme":
            module.use_mesh_evaluation()
        method = {"source": source, "method": module.k_grid_mode}
        if module.k_grid_mode == "pme":
            method.update(spacing=module.mesh_spacing(), order=module.pme_order)
        else:
            for parameters in module.topology_params().values():
                method.update(
                    {
                        name: value.tolist() if hasattr(value, "tolist") else value
                        for name, value in parameters.items()
                    }
                )
        methods.append(method)
    if periodic == "pme" and not methods:
        raise ValueError("No periodic reciprocal-space term to convert to PME")
    return tuple(methods)


def _prepare(
    model: torch.nn.Module,
    entries: tuple[tuple[execution.Request, execution.Target], ...],
    periodic: Literal["source", "pme"],
    tolerance: float,
) -> tuple[dict[str, Any], ...]:
    """Verify reference folding and measure the optional periodic approximation separately."""
    if any(
        fitting.needs_vacuum_descriptor()
        for fitting in model.modules()
        if hasattr(fitting, "needs_vacuum_descriptor")
    ):
        checks = _examples(model, entries)
        model.fold_vacuum_reference()
        for request, frames, reference in checks:
            target = frames.positions.device
            evaluate = execution.bind(
                model.to(target), request, execution.Target(target)
            )
            _check_outputs(evaluate(frames), reference, "isolated reference", tolerance)
    checks = _examples(model, entries) if periodic == "pme" else ()
    methods = _periodic_methods(model, periodic)
    for request, frames, reference in checks:
        target = frames.positions.device
        result = execution.bind(model.to(target), request, execution.Target(target))(
            frames
        )
        if not frames.pbc or all(item["source"] == "pme" for item in methods):
            _check_outputs(result, reference, "periodic preparation", tolerance)
            continue
        for name, value in result.items():
            error = (value - reference[name]).abs().max()
            if not torch.isfinite(error):
                raise ValueError(f"Non-finite periodic discrepancy for {name!r}")
            log.info(
                "PME verification: maximum absolute error for %s = %.6g %s",
                name,
                error.item(),
                reference.specs[name].unit or "",
            )
    return methods


def _verify_compression(
    compiled: tuple[Program, ...],
    original: torch.nn.Module,
    request: execution.Request,
    target: torch.device,
    description: Mapping[str, Any],
    tolerance: float,
) -> None:
    """Check that the generated computation depends on every claimed table."""
    evaluate = execution.bind(original.to(target), request, execution.Target(target))
    buffers = {table["buffer"] for table in description["tables"]}
    for program in compiled:
        missing = buffers - program.used_state
        if missing:
            raise ValueError(
                f"Generated outputs do not depend on tables {sorted(missing)}"
            )
        _check_outputs(
            program.reference,
            evaluate(program.frames),
            "compression",
            max(tolerance, 1e-8),
        )


def freeze(
    source: str | Path | SelectedSource | torch.nn.Module,
    destination: str | Path,
    *,
    task: str | None = None,
    entries: tuple[tuple[execution.Request, execution.Target], ...] | None = None,
    compression: Literal["off", "required", "auto"] = "off",
    periodic: Literal["source", "pme"] = "source",
    charge_spin: Sequence[float] | None = None,
    training_script: str | Path | None = None,
    dynamic_charge_spin: bool = False,
    accept: Callable[[Artifact], None] | None = None,
) -> Artifact:
    """Publish one task after loading and comparing each generated program.

    Without explicit entries, export the task's observables and supported
    local candidate interfaces on the default execution device.
    Each explicit (request, target) pair selects one input layout and device. Compression and changing the periodic method are separate
    transformations.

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
    protected = [item for item in (selected.file, training_script) if item is not None]
    check_output_paths([path, *log_destinations()], protected)
    model = selected.model
    if has_expert_router(model):
        raise ValueError("Merge dynamic experts with dp moe-merge before freezing")
    if entries is None:
        names = tuple(
            name
            for name in model.output_specs
            if name not in model.responses
            or model.responses[name].kind not in ("hessian", "hvp")
        )
        request = execution.Request(outputs=names)
        target = execution.Target(resolve_device())
        entries = ((request, target),)
        evaluate = execution.bind(model, request, target)
        if evaluate.supports_candidates:
            entries += ((request, execution.Target(target.device, "candidates")),)
        if evaluate.supports_domain_program:
            entries += ((request, execution.Target(target.device, "domain")),)
    if not entries or len({target.device.type for _, target in entries}) != 1:
        raise ValueError("Specify one or more entries for a single device type")
    programs = []
    devices = {
        target.device.index for _, target in entries if target.device.type == "cuda"
    }
    with torch.random.fork_rng(devices=devices), torch.inference_mode(False):
        if isinstance(source, (SelectedSource, torch.nn.Module)):
            model = deepcopy(model)
        model.eval().requires_grad_(False)
        # Frame sums can accumulate double-precision values even when
        # readout weights and their derivatives use single precision.
        single = any(p.dtype == torch.float32 for p in model.parameters())
        tolerance = 1e-5 if single else 1e-10
        model.to(entries[0][1].device)
        methods = _prepare(model, entries, periodic, tolerance)
        original = deepcopy(model) if compression != "off" else None
        description = compress(
            model,
            mode=compression,
            task=selected.task,
            training_script=training_script,
            charge_spin=charge_spin,
            dynamic_charge_spin=dynamic_charge_spin,
            destination=path,
        )
        for request, target in entries:
            model.to(target.device)
            levels = None
            if target.device.type == "cuda" and "DP_CUDA_INFER" not in os.environ:
                levels = {"DP_CUDA_INFER": "2"}
            with kernel_target(target.device, trace_levels=levels):
                compiled = execution.build_entry(model, request, target)
            if description is not None:
                _verify_compression(
                    compiled, original, request, target.device, description, tolerance
                )
            programs.extend(compiled)
    scheme = None
    scale = None
    if isinstance(model, NativeSpinModelBase):
        scheme = "native"
    elif isinstance(model, SpinModelBase):
        scheme = "virtual"
        scale = tuple(model.spin.get_virtual_scale_mask().tolist())
    selected_types = tuple(model.get_sel_type() or ())
    # Independently prepared layouts can produce distinct tensor objects
    # with identical bytes. Serialize each shared tensor once and reuse its
    # member across layouts. Shape, dtype and placement belong to each use.
    constants: dict[bytes, str] = {}

    @cache
    def constant(value: torch.Tensor) -> Constant:
        array = value.detach().cpu().numpy()
        data = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        member = constants.setdefault(
            data, f"data/deepmd/constants/{len(constants)}.bin"
        )
        return Constant(member, str(array.dtype), tuple(array.shape), value.device.type)

    info = Manifest(
        identity=uuid4().hex,
        task=selected.task,
        type_map=tuple(model.get_type_map()),
        cutoff=model.get_rcut(),
        entries=tuple(_entry(i, p, model, constant) for i, p in enumerate(programs)),
        output_kind=model_output_kind(model),
        bounded_neighbors=model_uses_bounded_neighbors(model),
        supports_partial_pbc=model.atomic_model.supports_partial_pbc(),
        selected_types=selected_types,
        spin_scheme=scheme,
        virtual_scale=scale,
        compression=description,
        periodic=methods,
        citations=selected.citations,
    )
    with staged_file_path(path, filename="model.pt2") as staged:
        artifact = Artifact(Path(staged), info)
        write(artifact.path, info, tuple(p.data for p in programs), constants=constants)
        _verify(artifact, programs, tolerance)
        if accept is not None:
            accept(artifact)
        check_output_paths([path, *log_destinations()], protected)
    return Artifact(path, info)
