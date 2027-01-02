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
    replace,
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
from deepmd.atomistic.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.deploy.loader import (
    bind_entries,
    deployment_precision,
)
from deepmd.deploy.manifest import (
    Constant,
    Entry,
    Manifest,
    TensorSpec,
    encode_parameter_units,
    frame_inputs,
)
from deepmd.deploy.package import (
    open_package,
    write,
)
from deepmd.dpmodel.assembly.expert_merge import (
    has_expert_router,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_output_kind,
    property_intensive,
)
from deepmd.dpmodel.composition.models.deep_spin import (
    SpinModelBase,
)
from deepmd.dpmodel.composition.models.native_spin import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.conditions.inputs import (
    frame_default_values,
)
from deepmd.dpmodel.definition.citations import (
    model_citation_keys,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter_placement,
)
from deepmd.execution.binding.entry import (
    reference_outputs,
    verification_frames,
    verification_neighbors,
)
from deepmd.execution.binding.evaluator import (
    resolve_equations,
)
from deepmd.execution.exchange.rows import (
    SingleDomain,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.execution.runtime.torch_version import (
    TORCH_VERSION,
    torch,
)
from deepmd.files.identity import (
    InputFile,
    check_output_paths,
)
from deepmd.files.log_file import (
    log_destinations,
)
from deepmd.files.models import (
    resolve_model_path,
)
from deepmd.files.publication import (
    staged_file_path,
)
from deepmd.tensors.device import (
    resolve_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
        Sequence,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.atomistic.quantities import (
        ModelOutputs,
        QuantitySpec,
    )
    from deepmd.execution.binding.entry import (
        Program,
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


@dataclass(frozen=True, slots=True)
class DomainCheck:
    """Device-independent input and reference rows for one domain entry."""

    positions: torch.Tensor
    types: torch.Tensor
    cell: torch.Tensor | None
    conditions: dict[str, torch.Tensor]
    outputs: dict[str, tuple[torch.Tensor, torch.Tensor, float]]

    @classmethod
    def from_program(
        cls, program: Program, reference: ModelOutputs, tolerance: float
    ) -> DomainCheck:
        frames = program.frames
        outputs = {}
        for name, value in reference.items():
            bound = _tolerance(value, tolerance, name in program.single_precision)
            outputs[name] = (value.detach().cpu(), reference.valid(name).cpu(), bound)
        return cls(
            frames.positions.cpu(),
            frames.atom_types.cpu(),
            None if frames.cell is None else frames.cell.cpu(),
            {key: row.values.cpu() for key, row in frames.conditions.items()},
            outputs,
        )


@dataclass(frozen=True, slots=True)
class StagedArtifact(Artifact):
    """Retain domain references only while the host validates the staged program."""

    domain_checks: tuple[DomainCheck, ...]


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


def _parameter_unit(
    name: str, spec: QuantitySpec, requested: Sequence[str] | None
) -> str | None:
    """Complete the selected input declaration without overriding known units."""
    width = spec.axes[-1]
    supplied = (
        None if requested is None else encode_parameter_units(name, width, requested)
    )
    if spec.unit is None:
        return supplied
    columns = (spec.unit,) * width if isinstance(spec.unit, str) else spec.unit
    source = encode_parameter_units(name, width, columns)
    if supplied is not None and source != supplied:
        raise ValueError(
            f"Conflicting {name} units: source {source!r}, requested {supplied!r}"
        )
    return source


def _conditions(
    model: torch.nn.Module, program: Program, units: Mapping[str, Sequence[str]]
) -> tuple[TensorSpec, ...]:
    conditions = []
    for name, observed in program.frames.conditions.items():
        if name == "first_atom_type":
            conditions.append(TensorSpec(name, "int64", (1,), "1"))
            continue
        spec = program.requirements.conditions[name]
        fixed = None
        ranges = None
        default = None
        unit = spec.unit
        if name == "charge_spin":
            fixed = program.fixed_charge_spin
            ranges = CHARGE_STATE_TABLE_RANGES
            unit = "1"
            if fixed is None and hasattr(model, "get_default_chg_spin"):
                default = frame_default_values(model.get_default_chg_spin())
        elif name in ("fparam", "aparam"):
            unit = _parameter_unit(name, spec, units.get(name))
            if name == "fparam" and hasattr(model, "get_default_fparam"):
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
    units: Mapping[str, Sequence[str]],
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
            getattr(model, "reference_columns", {}).get(name),
            f"contributors:{name}"
            if reference.contributions(name) is not None
            else None,
        )
        for name, value in reference.items()
    )
    key = f"entry_{index}"
    entry = Entry(
        entry_id=key,
        device=frames.positions.device.type,
        boundary="periodic" if frames.pbc else "open",
        layout=program.layout,
        neighbor_slots=program.neighbor_slots,
        exchange=program.exchange,
        remote_sources=program.remote_sources or None,
        edge_count=None if program.layout == "padded" else 0,
        frame_count=1 if program.layout == "domain" else 0,
        slot_count=0,
        inputs=frame_inputs(
            str(frames.positions.dtype).removeprefix("torch."),
            periodic=frames.pbc,
            cell_dtype=str(frames.cell.dtype).removeprefix("torch.")
            if frames.pbc
            else None,
            candidates=program.layout != "padded",
            stable_ids="stable_ids" in program.neighbor_names,
        )
        + _conditions(model, program, units),
        outputs=outputs,
        program=f"data/deepmd/programs/{key}.pt2" if program.data else None,
        size=len(program.data) if program.data else 0,
        operator=program.operator,
        operators=program.operators or None,
        constants=tuple(map(constant, program.constants)) or None,
        torch_version=TORCH_VERSION.public,
        min_frame_size=program.min_frame_size,
        max_frame_size=program.max_frame_size,
    )
    if tuple(slot.name for slot in entry.neighbor_inputs) != program.neighbor_names:
        raise ValueError(f"Invalid {program.layout} signature {program.neighbor_names}")
    return entry


def _tolerance(value: torch.Tensor, tolerance: float, single: bool) -> float:
    bound = max(tolerance, 1e-10 if value.dtype == torch.float64 else 1e-5)
    return max(bound, torch.finfo(torch.float32).eps) if single else bound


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
        bound = _tolerance(value, tolerance, name in single_precision)
        description = f"{label}: {name} ({reference.specs[name].unit})"
        torch.testing.assert_close(
            result[name],
            value,
            atol=bound,
            rtol=bound,
            msg=lambda detail, description=description: f"{description}\n{detail}",
        )


class _LocalSources:
    """A complete domain owns every source, including those read via halo copies."""

    def __init__(self, count: int) -> None:
        self.count = count

    def read_rows(self, owned: torch.Tensor) -> torch.Tensor:
        if len(owned) != self.count:
            raise ValueError("Each physical owner must supply exactly one source.")
        return owned[:0]

    def add_to_owners(self, rows: torch.Tensor) -> torch.Tensor:
        if len(rows):
            raise ValueError("Unexpected remote gradient in a complete domain.")
        return rows.new_zeros((self.count, rows.shape[1]))


class _MirrorDomain(SingleDomain):
    """Read every source through a copy in reverse owner order.

    A single participant keeps the exact whole-frame reference while exercising
    both the layer transfers and the return of endpoint contributions.
    """

    def __init__(self, count: int) -> None:
        self.remote = _LocalSources(count)

    def read_rows(self, owned: torch.Tensor) -> torch.Tensor:
        return owned.flip(0)

    def add_to_owners(self, copies: torch.Tensor) -> torch.Tensor:
        return copies.flip(0)

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        return share.clone()


def _with_copies(rows: torch.Tensor) -> torch.Tensor:
    return torch.cat((rows, rows.flip(1)), dim=1)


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
                frames = replace(
                    frames,
                    positions=_with_copies(frames.positions),
                    atom_types=_with_copies(frames.atom_types),
                    conditions={
                        slot.name: (
                            _with_copies(frames.conditions[slot.name].values)
                            if "atom" in slot.axes
                            else frames.conditions[slot.name]
                        )
                        for slot in entry.conditions
                    },
                )
                neighbors["source"] = (
                    frames.positions.shape[1] - 1 - neighbors["source"]
                )
                if "stable_ids" in neighbors:
                    neighbors["stable_ids"] = _with_copies(neighbors["stable_ids"])
                neighbors["partition"] = _MirrorDomain(len(neighbors["offsets"]) - 1)
            _check_outputs(
                evaluate(frames, **neighbors),
                reference,
                entry.entry_id,
                tolerance,
                program.single_precision,
            )


def _reference_target(target: execution.Target) -> execution.Target:
    """A complete search cannot recover holes in externally selected slots."""
    return target if target.layout == "selected" else replace(target, layout="padded")


def _examples(
    model: torch.nn.Module,
    entries: tuple[tuple[execution.Request, execution.Target], ...],
) -> list[
    tuple[
        execution.Request,
        execution.Target,
        AtomicFrames,
        dict[str, torch.Tensor],
        ModelOutputs,
    ]
]:
    checks = []
    for request, target in entries:
        target = _reference_target(target)
        evaluate = resolve_equations(model.to(target.device), request, target)
        for periodic in evaluate.computation.boundaries:
            frames = verification_frames(evaluate, periodic=periodic)
            rows = verification_neighbors(evaluate, frames)
            reference = reference_outputs(evaluate, frames, rows)
            checks.append((request, target, frames, rows, reference))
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
            method.update(
                spacing=module.mesh_spacing(),
                order=module.pme_order,
                channels=module.charge_net.dim_out,
            )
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
        for request, target, frames, rows, reference in checks:
            evaluate = resolve_equations(model.to(target.device), request, target)
            _check_outputs(
                reference_outputs(evaluate, frames, rows),
                reference,
                "isolated reference",
                tolerance,
            )
    checks = _examples(model, entries) if periodic == "pme" else ()
    methods = _periodic_methods(model, periodic)
    for request, target, frames, rows, reference in checks:
        evaluate = resolve_equations(model.to(target.device), request, target)
        result = reference_outputs(evaluate, frames, rows)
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
    target: execution.Target,
    description: Mapping[str, Any],
    tolerance: float,
) -> list[ModelOutputs]:
    """Check that the generated computation depends on every claimed table."""
    evaluate = resolve_equations(
        original.to(target.device), request, _reference_target(target)
    )
    references = []
    buffers = {table["buffer"] for table in description["tables"]}
    for program in compiled:
        missing = buffers - program.used_state
        if missing:
            raise ValueError(
                f"Generated outputs do not depend on tables {sorted(missing)}"
            )
        rows = {}
        if program.layout == "selected":
            rows = dict(zip(program.neighbor_names, program.neighbors, strict=True))
        reference = reference_outputs(evaluate, program.frames, rows)
        _check_outputs(
            program.reference, reference, "compression", max(tolerance, 1e-8)
        )
        references.append(reference)
    return references


def freeze(
    source: str | Path | SelectedSource | torch.nn.Module,
    destination: str | Path,
    *,
    task: str | None = None,
    fparam_units: Sequence[str] | None = None,
    aparam_units: Sequence[str] | None = None,
    entries: tuple[tuple[execution.Request, execution.Target], ...] | None = None,
    compression: Literal["off", "required", "auto"] = "off",
    periodic: Literal["source", "pme"] = "source",
    charge_spin: Sequence[float] | None = None,
    training_script: str | Path | None = None,
    dynamic_charge_spin: bool = False,
    accept: Callable[[StagedArtifact], None] | None = None,
) -> Artifact:
    """Publish one task after loading and comparing each generated program.

    Without explicit entries, export the task's observables and supported
    local candidate interfaces on the default execution device.
    Each explicit (request, target) pair selects one input layout and device. Compression and changing the periodic method are separate
    transformations.

    Supply one unit per frame or atom parameter column of the selected task
    with ``fparam_units`` or ``aparam_units``. These declarations supplement
    missing input units without converting values or changing source weights.
    A conflicting source unit raises ``ValueError``.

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
    protected = [] if selected.file is None else [selected.file]
    if training_script is not None:
        protected.append(InputFile(training_script))
    check_output_paths([path, *log_destinations()], protected)
    model = selected.model
    units = {
        name: columns
        for name, columns in (("fparam", fparam_units), ("aparam", aparam_units))
        if columns is not None
    }
    if hasattr(model, "atomic_model") and has_expert_router(model):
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
        target.require_deployment()
        entries = ((request, target),)
        evaluate = execution.bind(model, request, target)
        for name, columns in units.items():
            spec = evaluate.frame_requirements.conditions.get(name)
            if spec is None:
                raise ValueError(f"The selected task has no {name} input")
            _parameter_unit(name, spec, columns)
        if evaluate.supports_candidates:
            entries += ((request, execution.Target(target.device, "candidates")),)
        if outputs := evaluate.domain_outputs:
            domain = execution.Target(target.device, "domain")
            entries += ((execution.Request(outputs=outputs), domain),)
    elif not entries or len({target.device.type for _, target in entries}) != 1:
        raise ValueError("Specify one or more entries for a single device type")
    else:
        entries[0][1].require_deployment()
    programs = []
    checks = []
    devices = {
        target.device.index for _, target in entries if target.device.type == "cuda"
    }
    device = entries[0][1].device
    with (
        deployment_precision(device),
        torch.random.fork_rng(devices=devices),
        torch.inference_mode(False),
    ):
        if isinstance(source, (SelectedSource, torch.nn.Module)):
            model = deepcopy(model)
        model.eval().requires_grad_(False)
        # Frame sums can accumulate double-precision values even when
        # readout weights and their derivatives use single precision.
        single = any(p.dtype == torch.float32 for p in model.parameters())
        tolerance = 1e-5 if single else 1e-10
        model.to(device)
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
            protected=protected,
        )
        for request, target in entries:
            model.to(target.device)
            levels = None
            if target.device.type == "cuda" and "DP_CUDA_INFER" not in os.environ:
                levels = {"DP_CUDA_INFER": "2"}
            with kernel_target(target.device, trace_levels=levels):
                compiled = execution.build_entry(model, request, target)
            if description is None:
                references = [program.reference for program in compiled]
            else:
                references = _verify_compression(
                    compiled, original, request, target, description, tolerance
                )
            if accept is not None and target.layout == "domain":
                bound = tolerance if description is None else max(tolerance, 1e-8)
                checks.extend(
                    DomainCheck.from_program(p, reference, bound)
                    for p, reference in zip(compiled, references, strict=True)
                )
            programs.extend(compiled)
    scheme = None
    scale = None
    if isinstance(model, NativeSpinModelBase):
        scheme = "native"
    elif isinstance(model, SpinModelBase):
        scheme = "virtual"
        scale = tuple(model.spin.get_virtual_scale_mask().tolist())
    selected_types = (
        tuple(model.get_sel_type() or ()) if hasattr(model, "get_sel_type") else ()
    )
    type_map = programs[0].type_map
    if not type_map or any(program.type_map != type_map for program in programs):
        raise ValueError(
            "All deployment entries must declare the same nonempty type map"
        )
    atomic = getattr(model, "atomic_model", None)
    cutoff = (
        model.get_rcut()
        if hasattr(model, "get_rcut")
        else max(program.cutoff or 0.0 for program in programs)
    )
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

    kind = (
        model_output_kind(model)
        if hasattr(model, "model_output_type")
        else getattr(model, "output_kind", None)
    )
    info = Manifest(
        identity=uuid4().hex,
        task=selected.task,
        type_map=type_map,
        cutoff=cutoff,
        entries=tuple(
            _entry(i, p, model, constant, units) for i, p in enumerate(programs)
        ),
        output_kind=kind,
        intensive=property_intensive(model) if kind == "property" else None,
        bounded_neighbors=any(program.bounded_neighbors for program in programs),
        independent_points=getattr(model, "independent_points", False),
        supports_partial_pbc=atomic is not None and atomic.supports_partial_pbc(),
        selected_types=selected_types,
        spin_scheme=scheme,
        virtual_scale=scale,
        compression=description,
        periodic=methods,
        citations=selected.citations,
    )
    if missing := units.keys() - info.input_specs.keys():
        raise ValueError(f"No selected entry uses inputs {sorted(missing)}")
    with staged_file_path(path, filename="model.pt2") as staged:
        artifact = Artifact(Path(staged), info)
        write(artifact.path, info, tuple(p.data for p in programs), constants=constants)
        staged_file = artifact.path.lstat()
        with deployment_precision(device):
            _verify(artifact, programs, tolerance)
            if accept is not None:
                accept(StagedArtifact(artifact.path, info, tuple(checks)))
        check_output_paths([path, *log_destinations()], protected)
        current = artifact.path.lstat()
        if (
            not os.path.samestat(staged_file, current)
            or staged_file.st_size != current.st_size
            or staged_file.st_mtime_ns != current.st_mtime_ns
            or staged_file.st_ctime_ns != current.st_ctime_ns
        ):
            raise ValueError(
                f"Expected deployment {artifact.identity}, but the staged file changed"
            )
    return Artifact(path, info)
