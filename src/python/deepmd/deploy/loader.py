# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind named requests to the immutable programs of a deployment archive."""

from __future__ import (
    annotations,
)

import math
import shutil
import tempfile
import warnings
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.deploy.package import (
    Entry,
    Manifest,
    Package,
    TensorSpec,
    open_package,
)
from deepmd.execution.runtime import (
    TORCH_VERSION,
    torch,
)
from deepmd.quantities import (
    ModelOutputs,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
)

if TYPE_CHECKING:
    from torch._inductor.package import (
        AOTICompiledModel,
    )

    from deepmd.execution import (
        Request,
    )


def select_entries(
    info: Manifest, request: Request, target: torch.device, layout: str
) -> tuple[Entry, ...]:
    """Choose the first joint entry per boundary before consulting any bindings."""
    if request.features or request.parameter_gradients or request.feature_gradients:
        raise ValueError(
            "Feature extraction and parameter gradients require a .pt source"
        )
    if layout not in ("padded", "candidates"):
        raise ValueError(f"Python tensor evaluation does not support {layout!r}")
    requested = set(request.outputs)
    selected = {}
    for entry in info.entries:
        if (
            entry.layout == layout
            and entry.device == target.type
            and requested <= entry.output_specs.keys()
        ):
            required = frozenset(
                slot.name
                for slot in entry.conditions
                if slot.default_values is None and slot.fixed_values is None
            )
            current = selected.get(entry.boundary)
            if current is None or required < current[0]:
                selected[entry.boundary] = (required, entry)
    if not selected:
        raise ValueError(
            f"No joint deployment entry for {request.outputs} with {layout} on {target}"
        )
    return tuple(entry for _, entry in selected.values())


def _bind(package: Package, entry: Entry, target: torch.device) -> AOTICompiledModel:
    """Stage only the selected member for the path-based AOTInductor loader."""
    from torch._inductor.package import (
        AOTICompiledModel,
    )
    from torch.utils._pytree import (
        treespec_loads,
    )

    installed = TORCH_VERSION.public
    if entry.torch_version != installed:
        raise ValueError(
            f"{entry.entry_id} requires PyTorch {entry.torch_version}, got {installed}"
        )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "program.pt2"
        with package.open_program(entry) as source, path.open("wb") as output:
            shutil.copyfileobj(source, output, length=1 << 20)
        device = target.index if target.index is not None else -1
        loader = torch._C._aoti.AOTIModelPackageLoader(
            str(path), "model", False, 1, device
        )
    program = AOTICompiledModel(loader)
    metadata = program.get_metadata()
    if metadata["AOTI_DEVICE_KEY"] != target.type:
        raise ValueError(f"{entry.program} does not target {target.type}")
    if target.type == "cuda":
        major, minor = torch.cuda.get_device_capability(target)
        capability = f"{major}{minor}"
        if metadata.get("AOTI_COMPUTE_CAPABILITY") != capability:
            raise ValueError(
                f"{entry.program} does not target CUDA capability {capability}"
            )
    inputs, outputs = map(treespec_loads, loader.get_call_spec())
    names = [slot.name for slot in entry.outputs]
    names.extend(slot.validity for slot in entry.outputs if slot.validity)
    names.extend(slot.contributors for slot in entry.outputs if slot.contributors)
    result = outputs.unflatten(range(outputs.num_leaves))
    if (
        inputs.unflatten(range(inputs.num_leaves))
        != (tuple(range(len(entry.arguments))), {})
        or not isinstance(result, dict)
        or list(result) != names
    ):
        raise ValueError(
            f"Call signature differs from deployment entry {entry.entry_id}"
        )
    return program


def _condition(
    slot: TensorSpec, frames: AtomicFrames, types: torch.Tensor
) -> torch.Tensor | None:
    """Resolve missing rows, then validate before an index or precision conversion."""
    name = slot.name
    known = slot.fixed_values or slot.default_values
    dtype = getattr(torch, slot.dtype)
    observed = frames.conditions.get(name)
    extents = {"atom": types.shape[1], "xyz": 3}
    if name == "grid":
        if (
            observed is None
            or observed.values.ndim not in (2, 3)
            or observed.values.shape[-2] == 0
        ):
            raise ValueError("Expected at least one grid point per frame")
        extents["point"] = observed.values.shape[-2]
    tail = tuple(extents.get(axis, axis) for axis in slot.axes)
    shape = (frames.nframes, *tail)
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
    if values.shape not in (shape, tail, (1, *tail)):
        raise ValueError(
            f"Expected {name} with shape {tail} or {shape}, got {values.shape}"
        )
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
        raise ValueError("Candidates require offsets, source and image_shifts")
    if any(
        x.device != types.device or x.dtype != torch.int64
        for x in (offsets, source, shifts)
    ):
        raise ValueError("Candidates require int64 tensors on the frame device")
    count = source.numel()
    if (
        source.ndim != 1
        or shifts.shape != (count, 3)
        or offsets.shape != (types.numel() + 1,)
        or entry.edge_count not in (0, count)
    ):
        raise ValueError(
            "Candidate dimensions do not match the frame slots and edge count"
        )
    if (
        offsets[0] != 0
        or offsets[-1] != count
        or not torch.all(offsets[1:] >= offsets[:-1])
    ):
        raise ValueError("Candidate offsets must increase from zero to the edge count")
    if entry.boundary == "open" and torch.any(shifts != 0):
        raise ValueError("Open boundaries require zero image shifts")
    width = types.shape[1]
    # The row offsets delimit consecutive physical frames. Global index
    # bounds alone would allow a source to leak into the adjacent frame.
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
        stable_ids = torch.arange(width, dtype=torch.int64, device=types.device)
    if stable_ids.shape not in (types.shape, (width,)):
        raise ValueError("Expected a stable identifier per atom slot")
    return offsets, source, shifts, stable_ids.expand_as(types)


def _check_cells(info: Manifest, cells: torch.Tensor) -> None:
    """Validate the cell before image enumeration and report fixed-grid truncation."""
    cells = cells.double()
    volume = torch.linalg.det(cells).abs()
    if not torch.isfinite(cells).all() or torch.any(volume == 0):
        raise ValueError("Periodic frames require finite, invertible cells")
    if not info.periodic:
        return
    lengths = torch.linalg.vector_norm(cells, dim=-1)
    if torch.any(volume <= 1e-6 * lengths.prod(dim=-1)):
        raise ValueError("Reciprocal-space evaluation requires a well-conditioned cell")
    for method in info.periodic:
        if method["method"] == "fixed":
            bounds = lengths.new_tensor(method["bounds"])
            limits = lengths * (method["k_max"] / (2 * math.pi))
            beyond = torch.any(limits >= bounds + 1, dim=-1).reshape(-1)
            if torch.any(beyond):
                frame = torch.nonzero(beyond)[0, 0].item()
                required = limits.reshape(-1, 3)[frame].ceil().long().tolist()
                warnings.warn(
                    f"The k-space sum for frame {frame} may be truncated by "
                    f"the fixed grid {method['bounds']}. Increase k_grid_bounds to {required}.",
                    stacklevel=3,
                )


@dataclass(frozen=True, slots=True)
class Evaluator:
    """A bound request. Each boundary has an independent executable."""

    package: Package
    target: torch.device
    outputs: tuple[str, ...]
    _entries: dict[bool, Entry]

    def entry(self, pbc: bool) -> Entry:
        """Return the declaration selected for this boundary without loading code."""
        if not isinstance(pbc, bool) or pbc not in self._entries:
            raise ValueError("No matching deployment entry for this boundary")
        return self._entries[pbc]

    @property
    def frame_requirements(self) -> FrameRequirements:
        precision = {
            slot.name: slot.dtype
            for entry in self._entries.values()
            for slot in entry.inputs
            if slot.quantity.value_kind == "real"
        }
        conditions = {
            slot.name: slot.quantity
            for entry in self._entries.values()
            for slot in entry.conditions
        }
        return FrameRequirements(conditions=conditions, precision=precision)

    @property
    def input_specs(self) -> dict[str, FrameRequirements]:
        return {"frames": self.frame_requirements}

    def __call__(
        self,
        frames: AtomicFrames,
        *,
        offsets: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
        image_shifts: torch.Tensor | None = None,
        stable_ids: torch.Tensor | None = None,
    ) -> ModelOutputs:
        """Evaluate a padded batch with one boundary and preserve its atom order."""
        entry = self.entry(frames.pbc)
        info = self.package.info
        if frames.slot_offsets is not None or frames.point_offsets is not None:
            raise ValueError("Expected padded frames")
        unknown = frames.conditions.keys() - {slot.name for slot in entry.conditions}
        if unknown:
            raise ValueError(f"Unknown inputs for {entry.entry_id}: {sorted(unknown)}")
        if frames.type_map is not None and frames.type_map != info.type_map:
            raise ValueError(f"Expected deployment type order {info.type_map}")
        nf = frames.nframes
        n = frames.positions.shape[-2]
        if n == 0 or entry.frame_count not in (0, nf) or entry.atom_count not in (0, n):
            raise ValueError(
                f"{entry.entry_id} cannot evaluate {nf} frames of {n} slots"
            )
        positions = frames.positions.reshape(nf, n, 3)
        types = frames.atom_types.expand(nf, n)
        if types.dtype not in (torch.int64, torch.int32):
            raise ValueError("Expected integer atom types")
        args = [positions, types.to(torch.int64)]
        if frames.pbc:
            args.append(frames.cell.expand(nf, 3, 3))
        args.extend(_neighbors(entry, types, offsets, source, image_shifts, stable_ids))
        for slot in entry.conditions:
            value = _condition(slot, frames, types)
            if value is not None:
                args.append(value)
        for slot, arg in zip(entry.arguments, args, strict=True):
            if arg.device != self.target or str(arg.dtype) != f"torch.{slot.dtype}":
                raise ValueError(f"{slot.name} requires {slot.dtype} on {self.target}")
        reserved = int("grid" in frames.conditions)
        if torch.any((types < -1) | (types >= len(info.type_map) - reserved)):
            raise ValueError("Atom type index outside the deployment type map")
        if not torch.all(torch.isfinite(positions).all(dim=-1) | (types == -1)):
            raise ValueError("Real atoms require finite positions")
        if frames.pbc:
            _check_cells(info, frames.cell)
        key = (entry.entry_id, self.target)
        bindings = self.package.bindings
        with torch.cuda.device_of(positions):
            if key not in bindings:
                bindings[key] = _bind(self.package, entry, self.target)
            values = bindings[key](*(arg.contiguous() for arg in args))
        extents = {"atom": n, "xyz": 3}
        if reserved:
            extents["point"] = frames.conditions["grid"].values.shape[-2]
        validity = {}
        contributions = {}
        for slot in entry.outputs:
            if slot.name not in self.outputs:
                continue
            shape = (
                nf,
                *(
                    len(axis) if isinstance(axis, tuple) else extents.get(axis, axis)
                    for axis in slot.axes
                ),
            )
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
                validity[slot.name] = mask
            elif "atom" in slot.axes and slot.quantity.row_axis is not None:
                validity[slot.name] = types >= 0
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
    target: torch.device,
    expected: str | None = None,
    layout: str = "padded",
) -> Evaluator:
    """Load the programs serving a single joint request from a trusted archive."""
    package = source if isinstance(source, Package) else open_package(source)
    if expected is not None and expected != package.info.identity:
        raise ValueError(
            f"Expected deployment {expected!r}, got {package.info.identity!r}"
        )
    entries = select_entries(package.info, request, target, layout)
    return bind_entries(package, entries, request.outputs, target)


def bind_entries(
    package: Package,
    entries: tuple[Entry, ...],
    outputs: tuple[str, ...],
    target: torch.device,
) -> Evaluator:
    """Bind exact entries after selection or for individual publication checks."""
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    return Evaluator(
        package,
        target,
        outputs,
        {entry.boundary == "periodic": entry for entry in entries},
    )
