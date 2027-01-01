# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind named requests to the immutable programs of a deployment archive."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
    contextmanager,
    nullcontext,
)
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Self,
)

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
    condition_shape,
)
from deepmd.atomistic.neighbors import (
    original_first_types,
    stable_id_rows,
    validate_selected_rows,
    validate_selected_shape,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
)
from deepmd.deploy.aoti import (
    load_program,
    program_input,
)
from deepmd.deploy.package import (
    Package,
    open_package,
)
from deepmd.execution.runtime import native as _library
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.runtime.torch_version import (
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

    from deepmd.atomistic.quantities import (
        QuantitySpec,
    )
    from deepmd.deploy.manifest import (
        Entry,
        Manifest,
        TensorSpec,
    )
    from deepmd.execution import (
        Request,
        Target,
    )
    from deepmd.execution.exchange.rows import (
        Partition,
    )


@contextmanager
def deployment_precision(device: torch.device) -> Iterator[None]:
    """Keep generation and execution at the deployment session's precision."""
    policy = MatmulPrecisionPolicy(False, device=device, eval_precision="highest")
    with policy.applied(training=False), torch.autocast(device.type, enabled=False):
        yield


def select_entries(
    info: Manifest, request: Request, target: Target
) -> tuple[Entry, ...]:
    """Choose the first minimal input set per boundary in declaration order."""
    if request.step is not None:
        raise ValueError("Deployment entries do not support a difference step")
    if request.features or request.parameter_gradients or request.feature_gradients:
        raise ValueError(
            "Feature extraction and parameter gradients require a .pt source"
        )
    layout = target.layout
    requested = set(request.outputs)
    candidates: dict[str, list[tuple[frozenset[str], Entry]]] = {}
    missing_native = False
    for entry in info.entries:
        if (
            entry.layout == layout
            and entry.device == target.device.type
            and (
                target.geometry_dtype is None
                or getattr(torch, entry.inputs[0].dtype) == target.geometry_dtype
            )
            and requested <= entry.output_specs.keys()
        ):
            if entry.requires_native and _library.installed() is None:
                missing_native = True
                continue
            required = frozenset(
                slot.name
                for slot in entry.conditions
                if slot.default_values is None and slot.fixed_values is None
            )
            candidates.setdefault(entry.boundary, []).append((required, entry))
    if not candidates:
        if missing_native:
            raise RuntimeError(
                f"Deployment {info.identity} requires the native DeePMD library for {request.outputs}"
            )
        raise ValueError(
            f"No joint deployment entry for {request.outputs} with {layout} on {target}"
        )
    return tuple(
        next(
            entry
            for required, entry in group
            if not any(other < required for other, _ in group)
        )
        for group in candidates.values()
    )


def _runner(
    package: Package, entry: Entry, target: torch.device
) -> Callable[..., dict[str, torch.Tensor]]:
    key = (entry.entry_id, target)
    with package.binding_lock:
        if key not in package.bindings:
            package.bindings[key] = _bind(package, entry, target)
        return package.bindings[key]


def _bind(
    package: Package, entry: Entry, target: torch.device
) -> Callable[..., dict[str, torch.Tensor]]:
    """Load only the selected installed function or generated program."""
    if entry.layout == "domain":
        # AOTI resolves layer transfers while loading the program.
        import deepmd.execution.exchange.domain  # noqa: F401

    if entry.requires_native:
        return package.native_program().bind(entry, target)

    return load_program(package, entry, target)


def _condition(
    slot: TensorSpec, frames: AtomicFrames, types: torch.Tensor
) -> torch.Tensor | None:
    """Resolve missing rows, then validate before an index or precision conversion."""
    name = slot.name
    known = slot.fixed_values or slot.default_values
    dtype = getattr(torch, slot.dtype)
    observed = frames.conditions.get(name)
    shape = condition_shape(frames, name, slot.quantity)
    if name == "grid" and shape[1] == 0:
        raise ValueError("Expected at least one grid point per frame")
    if observed is None:
        if known is None:
            raise ValueError(f"Missing required deployment input {name}")
        if slot.fixed_values is not None:
            return None
        return torch.tensor(known, dtype=dtype, device=types.device).expand(shape)
    values = observed.values
    if not isinstance(values, torch.Tensor) or values.device != types.device:
        raise ValueError(f"Expected {name} as a tensor on {types.device}")
    if values.dtype == torch.bool or values.is_complex():
        raise ValueError(f"Expected real-valued {name}, got {values.dtype}")
    values = values.expand(shape)
    present = observed.frame_present
    if observed.row_present is not None:
        # AtomicFrames also accepts an unbatched mask for a single frame.
        present = observed.row_present.reshape(shape[:2])
    if present is not None:
        if present.device != types.device:
            raise ValueError(f"Expected {name} mask on {types.device}")
        if known is not None:
            mask = present.reshape(
                *present.shape, *((1,) * (values.ndim - present.ndim))
            )
            values = torch.where(
                mask, values, torch.tensor(known, device=types.device, dtype=dtype)
            )
        elif not torch.all(
            present | (types < 0)
            if present.ndim == 2 and "atom" in slot.axes
            else present
        ):
            raise ValueError(f"Missing {name} values without a default")
    if "atom" in slot.axes:
        values = torch.where((types >= 0)[..., None], values, 0)
    if slot.index_ranges:
        bounds = torch.tensor(slot.index_ranges, device=types.device, dtype=torch.int64)
        if not torch.all(
            (values == values.trunc())
            & (values >= bounds[:, 0])
            & (values < bounds[:, 1])
        ):
            raise ValueError(f"Expected integer {name} within {slot.index_ranges}")
    if slot.fixed_values is not None:
        fixed = torch.tensor(slot.fixed_values, device=types.device, dtype=dtype)
        if not torch.all(values == fixed):
            raise ValueError(f"Program requires fixed {name} {slot.fixed_values}")
        return None
    values = values.to(dtype)
    if values.is_floating_point() and not torch.isfinite(values).all():
        raise ValueError(f"Nonfinite deployment values in {name}")
    return values


def _neighbors(
    entry: Entry,
    types: torch.Tensor,
    offsets: torch.Tensor | None,
    source: torch.Tensor | None,
    shifts: torch.Tensor | None,
    stable_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    if entry.layout == "padded":
        if any(x is not None for x in (offsets, source, shifts, stable_ids)):
            raise ValueError("Whole-frame entries build their own neighbors")
        return ()
    if offsets is None or source is None or shifts is None:
        raise ValueError(f"{entry.layout} requires offsets, source and image_shifts")
    if entry.layout == "selected":
        if stable_ids is not None:
            raise ValueError("Selected slots do not consume stable_ids")
        assert entry.neighbor_slots is not None
        # Device producers and the CPU SDK validate record values. A vacant
        # batch must be checked before replacing its offsets for execution.
        if types.is_cuda or (entry.requires_native and types.numel() > 0):
            validate_selected_shape(
                offsets, source, shifts, types, entry.neighbor_slots
            )
        else:
            validate_selected_rows(
                offsets,
                source,
                shifts,
                types,
                entry.boundary == "periodic",
                entry.neighbor_slots,
            )
        return offsets, source, shifts
    if any(
        x.device != types.device or x.dtype != torch.int64
        for x in (offsets, source, shifts)
    ):
        raise ValueError("Candidates require int64 tensors on the frame device")
    count = source.numel()
    if (
        source.ndim != 1
        or shifts.shape != (count, 3)
        or offsets.ndim != 1
        or (entry.layout != "domain" and len(offsets) != types.numel() + 1)
        or not 1 <= len(offsets) <= types.numel() + 1
        or entry.edge_count not in (0, count)
    ):
        raise ValueError(
            "Candidate dimensions do not match the frame slots and edge count"
        )
    width = types.shape[1]
    if not entry.requires_native or types.is_cuda:
        # The SDK validates host indices itself. On CUDA the producer must
        # check the complete CSR before the first indirect read.
        valid = (
            (offsets[0] == 0)
            & (offsets[-1] == count)
            & torch.all(offsets[1:] >= offsets[:-1])
        )
        if not valid:
            raise ValueError(
                "Candidate offsets must increase from zero to the edge count"
            )
        if entry.boundary == "open" and torch.any(shifts != 0):
            raise ValueError("Open boundaries require zero image shifts")
        if entry.layout == "domain":
            if torch.any((source < 0) | (source >= width)):
                raise ValueError("Domain source index outside the partition")
        elif count:
            if not width:
                raise ValueError("Candidate edges require nonempty frames")
            # Consecutive frame boundaries prevent an in-range source from
            # referring to a different physical frame.
            frame = torch.searchsorted(
                offsets[width::width].contiguous(),
                torch.arange(count, dtype=torch.int64, device=types.device),
                right=True,
            )
            if torch.any(source // width != frame):
                raise ValueError("Candidate sources must belong to the center's frame")
    if not any(slot.name == "stable_ids" for slot in entry.inputs):
        if stable_ids is not None:
            raise ValueError("This entry does not consume stable_ids")
        return offsets, source, shifts
    if stable_ids is None:
        if entry.layout == "domain":
            raise ValueError("Ranked domain neighbors require stable atom IDs")
        stable_ids = torch.arange(width, dtype=torch.int64, device=types.device)
    return offsets, source, shifts, stable_id_rows(stable_ids, types.shape[0], width)


def _vacant_inputs(entry: Entry, args: list[torch.Tensor], nf: int) -> None:
    """Represent a zero-width batch with one vacant slot per frame.

    The generated atom axis starts at one. Omitted physical rows carry no
    conditions or edges, while frame-level conditions and outputs remain
    those of the actual calculation.
    """
    width = sum(entry.neighbor_slots or ())
    for i, (slot, arg) in enumerate(zip(entry.arguments, args, strict=True)):
        if slot.name == "offsets":
            args[i] = (
                torch.arange(nf + 1, device=arg.device, dtype=arg.dtype) * width
                if width
                else arg.new_zeros(nf + 1)
            )
        elif slot.name == "source" and width:
            args[i] = arg.new_full((nf * width,), -1)
        elif slot.name == "image_shifts" and width:
            args[i] = arg.new_zeros((nf * width, 3))
        elif "atom" in slot.axes:
            fill = -1 if slot.name == "atom_types" else 0
            args[i] = arg.new_full((nf, 1, *arg.shape[2:]), fill)


def _check_cells(
    info: Manifest, cells: torch.Tensor, geometry_dtype: torch.dtype
) -> None:
    """Validate the cell before image enumeration and report fixed-grid truncation."""
    from deepmd.atomistic.cell import (
        validate_cells,
    )

    if not info.periodic:
        validate_cells(cells)
        return
    from deepmd.dpmodel.neighbor.topology.reciprocal import (
        check_fixed_grid,
        k_grid_bounds_of_cells,
        mesh_dims_of_cells,
    )

    # Validate dynamic extents before the compiled program narrows them
    # to int64 and allocates mode indices or FFT buffers.
    box = cells.detach().cpu()
    validate_cells(box, reciprocal=True)
    if box.dtype != geometry_dtype:
        validate_cells(box.to(geometry_dtype))
    for method in info.periodic:
        if method["method"] == "pme":
            mesh_dims_of_cells(
                box, method["spacing"], channels=method["channels"], full_fft=True
            )
        elif method["method"] == "ragged":
            k_grid_bounds_of_cells(box, method["k_max"], batched=True)
        else:
            check_fixed_grid(box, method["bounds"], method["k_max"])


@dataclass(frozen=True, slots=True)
class Evaluator:
    """A bound request. Each boundary has an independent executable."""

    package: Package
    target: torch.device
    outputs: tuple[str, ...]
    _entries: dict[bool, Entry]
    _resources: ExitStack | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the archive only if this evaluator opened it."""
        if self._resources is not None:
            self._resources.close()

    def entry(self, pbc: bool) -> Entry:
        """Return the declaration selected for this boundary without loading code."""
        if not isinstance(pbc, bool) or pbc not in self._entries:
            raise ValueError("No matching deployment entry for this boundary")
        return self._entries[pbc]

    @property
    def frame_requirements(self) -> FrameRequirements:
        # Readers can encounter either boundary before splitting the frames.
        precision = {}
        for entry in self._entries.values():
            for slot in entry.inputs:
                if slot.quantity.value_kind == "real" and (
                    slot.name not in precision or slot.dtype == "float64"
                ):
                    precision[slot.name] = slot.dtype
        conditions = {
            slot.name: slot.quantity
            for entry in self._entries.values()
            for slot in entry.conditions
        }
        return FrameRequirements(conditions=conditions, precision=precision)

    @property
    def input_specs(
        self,
    ) -> dict[str, FrameRequirements | QuantitySpec | type[Partition]]:
        """Declare both frame columns and separately supplied neighbor tensors."""
        inputs: dict[str, FrameRequirements | QuantitySpec | type[Partition]] = {
            "frames": self.frame_requirements
        }
        for entry in self._entries.values():
            inputs.update((slot.name, slot.quantity) for slot in entry.neighbor_inputs)
            if entry.layout == "domain":
                from deepmd.execution.exchange.rows import (
                    NativePartition,
                    Partition,
                )

                if entry.requires_native:
                    inputs["partition"] = NativePartition
                else:
                    inputs.setdefault("partition", Partition)
        return inputs

    @property
    def native_domains(self) -> frozenset[bool]:
        """Boundary choices that require a native agreement callback."""
        return frozenset(
            periodic
            for periodic, entry in self._entries.items()
            if entry.layout == "domain" and entry.requires_native
        )

    def _arguments(
        self,
        entry: Entry,
        frames: AtomicFrames,
        offsets: torch.Tensor | None,
        source: torch.Tensor | None,
        image_shifts: torch.Tensor | None,
        stable_ids: torch.Tensor | None,
        partition: Partition | None,
    ) -> list[torch.Tensor]:
        info = self.package.info
        if (entry.layout == "domain") != (partition is not None):
            raise ValueError("Supply a partition exactly for domain execution")
        if frames.slot_offsets is not None or frames.point_offsets is not None:
            raise ValueError("Expected padded frames")
        unknown = frames.conditions.keys() - {slot.name for slot in entry.conditions}
        if unknown:
            raise ValueError(f"Unknown inputs for {entry.entry_id}: {sorted(unknown)}")
        if frames.type_map is not None and frames.type_map != info.type_map:
            raise ValueError(f"Expected deployment type order {info.type_map}")
        nf = frames.nframes
        n = frames.positions.shape[-2]
        if entry.frame_count not in (0, nf) or entry.slot_count not in (0, n):
            raise ValueError(
                f"{entry.entry_id} cannot evaluate {nf} frames of {n} slots"
            )
        positions = frames.positions.reshape(nf, n, 3)
        types = frames.atom_types.expand(nf, n)
        if entry.min_frame_size or entry.max_frame_size is not None:
            counts = (types >= 0).sum(-1)
            if torch.any(counts < entry.min_frame_size):
                raise ValueError(
                    f"Each frame requires at least {entry.min_frame_size} real atoms"
                )
            if entry.max_frame_size is not None and torch.any(
                counts > entry.max_frame_size
            ):
                raise ValueError(
                    f"Each frame accepts at most {entry.max_frame_size} real atoms"
                )
        if types.dtype not in (torch.int64, torch.int32):
            raise ValueError("Expected integer atom types")
        args = [positions, types.to(torch.int64)]
        if frames.pbc:
            args.append(frames.cell.expand(nf, 3, 3))
        args.extend(_neighbors(entry, types, offsets, source, image_shifts, stable_ids))
        for slot in entry.conditions:
            if slot.name == "first_atom_type":
                value = original_first_types(
                    frames, stable_ids, len(info.type_map), layout=entry.layout
                )
            else:
                value = _condition(slot, frames, types)
            if value is not None:
                args.append(value)
        for slot, arg in zip(entry.arguments, args, strict=True):
            if arg.device != self.target or str(arg.dtype) != f"torch.{slot.dtype}":
                raise ValueError(f"{slot.name} requires {slot.dtype} on {self.target}")
        reserved = int("grid" in frames.conditions)
        # The SDK validates complete CPU frames while borrowing their storage.
        # Device producers own these checks before submitting any device work.
        if not entry.requires_native or positions.is_cuda:
            if torch.any((types < -1) | (types >= len(info.type_map) - reserved)):
                raise ValueError("Atom type index outside the deployment type map")
            if not torch.all(torch.isfinite(positions).all(dim=-1) | (types == -1)):
                raise ValueError("Real atoms require finite positions")
        # Native reciprocal entries validate their own FFT or mode layout
        # in the SDK, including cells supplied directly on the device.
        if frames.pbc and (
            not entry.requires_native or (positions.is_cuda and not info.periodic)
        ):
            _check_cells(info, args[2], positions.dtype)
        return args

    def __call__(
        self,
        frames: AtomicFrames,
        *,
        offsets: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
        image_shifts: torch.Tensor | None = None,
        stable_ids: torch.Tensor | None = None,
        partition: Partition | None = None,
    ) -> ModelOutputs:
        """Evaluate complete frames or a domain in owned-then-copy order.

        Before calling, hosts agree on the group, program, entry, cell,
        boundary and effective frame conditions including fparam and charge_spin.
        Copies must match their owners' atomic inputs. Native entries require
        a NativePartition with a working agreement callback on every rank.
        Offsets describe owned centers only. Each rank executes the entry's
        full transfer sequence regardless of the locally selected outputs.
        """
        entry = self.entry(frames.pbc)
        preparation = nullcontext()
        if entry.layout == "domain" and entry.requires_native:
            from deepmd.deploy._c_transport import (
                preparing,
            )

            preparation = preparing(partition)
        with preparation:
            args = self._arguments(
                entry, frames, offsets, source, image_shifts, stable_ids, partition
            )
        positions, types = args[:2]
        nf, n = types.shape
        owned = n if partition is None else len(offsets) - 1
        local_shares = partition is not None and not entry.requires_native
        scope = nullcontext()
        if local_shares:
            from deepmd.execution.exchange.domain import (
                transport,
            )

            if entry.remote_sources and getattr(partition, "remote", None) is None:
                raise ValueError("Open long-range sums require all remote sources")
            scope = transport(partition, owned, n)
        elif n == 0 and partition is None:
            _vacant_inputs(entry, args, nf)
        with torch.cuda.device_of(positions), deployment_precision(self.target), scope:
            run = _runner(self.package, entry, self.target)
            if entry.requires_native:
                values = run(args, self.outputs, partition)
            else:
                values = run(*(program_input(arg) for arg in args))
        if n == 0 and partition is None:
            values = dict(values)
            for slot in entry.outputs:
                if slot.name not in values:
                    continue
                if "atom" in slot.axes:
                    values[slot.name] = values[slot.name].narrow(
                        1 + slot.axes.index("atom"), 0, 0
                    )
                    if slot.validity:
                        values[slot.validity] = values[slot.validity][:, :0]
                if slot.contributors:
                    values[slot.contributors] = values[slot.contributors][:, :0]
        grid = frames.conditions.get("grid")
        points = grid.values.shape[-2] if grid is not None else None
        validity = {}
        contributions = {}
        for slot in entry.outputs:
            if slot.name not in self.outputs and not local_shares:
                continue
            atoms = n if local_shares and slot.name in entry.exchange else owned
            shape = slot.shape(nf, atoms, points)
            value = values[slot.name]
            if (
                value.device != self.target
                or value.shape != shape
                or value.dtype != getattr(torch, slot.dtype)
            ):
                raise ValueError(
                    f"{entry.entry_id} output {slot.name!r} requires {shape} "
                    f"of {slot.dtype} on {self.target}, got {tuple(value.shape)} "
                    f"of {value.dtype} on {value.device}"
                )
            if slot.contributors:
                mask = values[slot.contributors]
                if (
                    mask.device != self.target
                    or mask.shape != types.shape
                    or mask.dtype != torch.bool
                ):
                    raise ValueError(f"Invalid contributor mask {slot.contributors}")
                contributions[slot.name] = mask
            if slot.validity:
                mask = values[slot.validity]
                if mask.device != self.target:
                    raise ValueError(
                        f"{slot.validity} requires {self.target}, got {mask.device}"
                    )
                if partition is not None and (
                    mask.shape != (nf, atoms) or mask.dtype != torch.bool
                ):
                    raise ValueError(f"Invalid domain mask {slot.validity}")
                validity[slot.name] = mask
            elif "atom" in slot.axes and slot.quantity.row_axis is not None:
                validity[slot.name] = types[:, :atoms] >= 0
        if local_shares:
            from deepmd.execution.exchange.rows import (
                DomainShares,
                return_outputs,
            )

            shares = DomainShares(
                {slot.name: values[slot.name] for slot in entry.outputs},
                validity,
                entry.exchange,
            )
            values, validity = return_outputs(shares, owned, partition)
            validity = {
                name: validity[name] for name in self.outputs if name in validity
            }
        return ModelOutputs(
            {name: values[name] for name in self.outputs},
            entry.output_specs,
            validity,
            contributions=contributions,
        )


def load(
    source: str | Path | Package,
    *,
    request: Request,
    target: Target,
    expected: str | None = None,
) -> Evaluator:
    """Load the programs serving a single joint request from a trusted archive."""
    with ExitStack() as resources:
        if isinstance(source, Package):
            package = source
            if expected is not None and expected != package.info.identity:
                raise ValueError(
                    f"Expected deployment {expected!r}, got {package.info.identity!r}"
                )
        else:
            package = resources.enter_context(open_package(source, expected=expected))
        entries = select_entries(package.info, request, target)
        evaluator = bind_entries(package, entries, request.outputs, target.device)
        return replace(evaluator, _resources=resources.pop_all())


def bind_entries(
    package: Package,
    entries: tuple[Entry, ...],
    outputs: tuple[str, ...],
    target: torch.device,
) -> Evaluator:
    """Bind exact entries after selection or for individual publication checks."""
    # A rank-local loader failure must precede the host's group agreement.
    # Complete frames can still load each boundary on first use.
    for entry in entries:
        if entry.layout == "domain":
            with (
                torch.cuda.device(target) if target.type == "cuda" else nullcontext(),
                deployment_precision(target),
            ):
                _runner(package, entry, target)
    return Evaluator(
        package,
        target,
        outputs,
        {entry.boundary == "periodic": entry for entry in entries},
    )
