# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind named requests to the immutable programs of a deployment archive."""

from __future__ import (
    annotations,
)

import shutil
import tempfile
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
    info: Manifest, request: Request, target: torch.device
) -> tuple[Entry, ...]:
    """Choose the first joint entry per boundary before consulting any bindings."""
    if request.features or request.parameter_gradients or request.feature_gradients:
        raise ValueError(
            "Feature extraction and parameter gradients require a .pt source"
        )
    requested = set(request.outputs)
    selected = {}
    for entry in info.entries:
        if (
            entry.layout == "padded"
            and entry.device == target.type
            and requested <= entry.output_specs.keys()
        ):
            selected.setdefault(entry.boundary, entry)
    if not selected:
        raise ValueError(f"No joint deployment entry for {request.outputs} on {target}")
    return tuple(selected.values())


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
    if program.get_metadata()["AOTI_DEVICE_KEY"] != target.type:
        raise ValueError(f"{entry.program} does not target {target.type}")
    inputs, outputs = map(treespec_loads, loader.get_call_spec())
    names = [slot.name for slot in entry.outputs]
    names.extend(slot.validity for slot in entry.outputs if slot.validity)
    result = outputs.unflatten(range(outputs.num_leaves))
    if (
        inputs.unflatten(range(inputs.num_leaves))
        != (tuple(range(len(entry.inputs))), {})
        or not isinstance(result, dict)
        or list(result) != names
    ):
        raise ValueError(
            f"Call signature differs from deployment entry {entry.entry_id}"
        )
    return program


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
        }
        return FrameRequirements(precision=precision)

    @property
    def input_specs(self) -> dict[str, FrameRequirements]:
        return {"frames": self.frame_requirements}

    def __call__(self, frames: AtomicFrames) -> ModelOutputs:
        """Evaluate a padded batch with one boundary and preserve its atom order."""
        entry = self.entry(frames.pbc)
        info = self.package.info
        if frames.slot_offsets is not None or frames.conditions:
            raise ValueError("Expected padded frames without additional conditions")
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
        for slot, arg in zip(entry.inputs, args, strict=True):
            if arg.device != self.target or str(arg.dtype) != f"torch.{slot.dtype}":
                raise ValueError(f"{slot.name} requires {slot.dtype} on {self.target}")
        if torch.any((types < -1) | (types >= len(info.type_map))):
            raise ValueError("Atom type index outside the deployment type map")
        if not torch.all(torch.isfinite(positions).all(dim=-1) | (types == -1)):
            raise ValueError("Real atoms require finite positions")
        if frames.pbc and (
            not torch.isfinite(frames.cell).all()
            or torch.any(torch.linalg.det(frames.cell) == 0)
        ):
            raise ValueError("Periodic frames require finite, invertible cells")
        key = (entry.entry_id, self.target)
        bindings = self.package.bindings
        if key not in bindings:
            bindings[key] = _bind(self.package, entry, self.target)
        values = bindings[key](*(arg.contiguous() for arg in args))
        extents = {"atom": n, "xyz": 3}
        validity = {}
        for slot in entry.outputs:
            if slot.name not in self.outputs:
                continue
            shape = (nf, *(extents.get(axis, axis) for axis in slot.axes))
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
            if slot.validity:
                mask = values[slot.validity]
                if mask.device != self.target:
                    raise ValueError(
                        f"{slot.validity} requires {self.target}, got {mask.device}"
                    )
                validity[slot.name] = mask
            elif slot.quantity.row_axis is not None:
                validity[slot.name] = types >= 0
        return ModelOutputs(
            {name: values[name] for name in self.outputs}, entry.output_specs, validity
        )


def load(
    source: str | Path | Package,
    *,
    request: Request,
    target: torch.device,
    expected: str | None = None,
) -> Evaluator:
    """Load the programs serving a single joint request from a trusted archive."""
    package = source if isinstance(source, Package) else open_package(source)
    if expected is not None and expected != package.info.identity:
        raise ValueError(
            f"Expected deployment {expected!r}, got {package.info.identity!r}"
        )
    entries = select_entries(package.info, request, target)
    return bind_entries(package, entries, request.outputs, target)


def bind_entries(
    package: Package,
    entries: tuple[Entry, ...],
    outputs: tuple[str, ...],
    target: torch.device,
) -> Evaluator:
    """Bind exact entries after selection or for individual publication checks."""
    return Evaluator(
        package,
        target,
        outputs,
        {entry.boundary == "periodic": entry for entry in entries},
    )
