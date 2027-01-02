# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select a model once and bind predictions to its state and device."""

from __future__ import (
    annotations,
)

import hashlib
import json
import math
import os
from contextlib import (
    ExitStack,
    nullcontext,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    field,
    replace,
)
from itertools import (
    chain,
)
from types import (
    MappingProxyType,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
)
from weakref import (
    WeakSet,
)

import numpy as np

from deepmd import (
    execution,
)
from deepmd.atomistic.cell import (
    validate_cells,
)
from deepmd.atomistic.quantities import (
    Array,
    ModelOutputs,
    Prediction,
    QuantitySpec,
)
from deepmd.config.task_names import (
    TaskSelection,
)
from deepmd.deploy.package import (
    Package,
    open_package,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter_placement,
)
from deepmd.execution.runtime.batching import (
    AutoBatchSize,
    OutOfMemoryError,
)
from deepmd.execution.runtime.cache import (
    BoundedCache,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    PredictionPrecision,
    prediction_precision,
    prediction_scope,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.execution.runtime.torch_version import (
    torch,
)
from deepmd.execution.search.verlet import (
    Verlet,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.log_file import (
    log_destinations,
)
from deepmd.files.models import (
    resolve_model_path,
)
from deepmd.infer.prediction.arrays import (
    HostResults,
    bind_frames,
    device_frames,
    groups,
)
from deepmd.tensors.device import (
    resolve_device,
)
from deepmd.tensors.transfer import (
    host_tensor,
    require_state_dtypes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )

    from deepmd import (
        checkpoint,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
        FrameRequirements,
    )
    from deepmd.deploy.loader import Evaluator as Deployment
    from deepmd.deploy.manifest import (
        Entry,
    )
    from deepmd.dpmodel.descriptor.representation.features import (
        TypeEmbedding,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.files.identity import (
        InputFile,
    )

type Result = ModelOutputs | Prediction
type BatchSize = int | Literal["auto"]

_POINT_LIMIT = 4096


def _ordered_names(
    names: Sequence[str] | None,
    specs: Mapping[str, QuantitySpec],
    kind: str,
) -> tuple[str, ...]:
    if names is None:
        return ()
    if not names or isinstance(names, str):
        raise ValueError(f"Expected a nonempty sequence of {kind} names, got {names!r}")
    for name in names:
        if not isinstance(name, str) or name not in specs:
            raise ValueError(
                f"Unknown {kind} {name!r}. Available names are {tuple(specs)}"
            )
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {kind} in {names!r}")
    return tuple(name for name in specs if name in names)


@dataclass(slots=True, eq=False, weakref_slot=True)
class Prepared:
    """A joint computation bound to the lifetime of one session."""

    _session: Session
    _evaluate: Evaluator | Deployment | None
    _reuse_neighbors: bool
    # A closed rank must still reject a native submission with its peers.
    _native_domains: frozenset[bool]
    _batch_size: AutoBatchSize | None = None
    forward_calls: int = field(default=0, init=False)

    @property
    def frame_requirements(self) -> FrameRequirements:
        self._session._require_open()
        return self._evaluate.frame_requirements

    @property
    def input_specs(self) -> Mapping[str, FrameRequirements | QuantitySpec]:
        self._session._require_open()
        specs = self._evaluate.input_specs
        if not self._reuse_neighbors:
            return specs
        return {
            name: spec
            for name, spec in specs.items()
            if name not in ("offsets", "source", "image_shifts")
        }

    def __call__(self, frames: AtomicFrames, **inputs: Any) -> Result:
        """Evaluate device tensors without transferring or splitting the frames.

        Before a domain call, hosts agree on the group, program, entry, cell,
        boundary and effective frame conditions including fparam and charge_spin.
        Copies carry their owners' atom types, spin and atomic parameters.
        """
        return self._run(frames, None, **inputs)

    def geometry_dtypes(self, periodic: bool) -> tuple[torch.dtype, torch.dtype | None]:
        """Return the position and physical cell dtypes, omitting open cells."""
        session = self._session
        session._require_open()
        if session.deployed:
            slots = self._evaluate.entry(periodic).inputs
            positions = getattr(torch, slots[0].dtype)
            cell = getattr(torch, slots[2].dtype) if periodic else None
            return positions, cell
        positions = session.precision
        assert positions is not None
        if not isinstance(periodic, bool):
            raise ValueError("Group fully periodic and open frames separately")
        if not periodic:
            return positions, None
        precision = self._evaluate.frame_requirements.precision.get("cell")
        return positions, positions if precision is None else getattr(torch, precision)

    def _validate_search_cell(self, cell: Array) -> None:
        """Reject ill-conditioned reciprocal cells before enumerating images."""
        if self._session.deployed:
            reciprocal = bool(self._session._source.info.periodic)
        else:
            from deepmd.dpmodel.neighbor.topology.requirements import (
                has_periodic_topology,
            )

            reciprocal = has_periodic_topology(self._evaluate.computation.topologies)
        if reciprocal:
            if isinstance(cell, np.ndarray):
                cell = cell.astype(np.float64, copy=False)
            validate_cells(cell, reciprocal=True)

    def _check_geometry(self, frames: AtomicFrames) -> AtomicFrames:
        session = self._session
        positions, cell = self.geometry_dtypes(frames.pbc)
        for name, dtype in (("positions", positions), ("cell", cell or positions)):
            value = getattr(frames, name)
            if value is None:
                continue
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Expected a tensor for {name}. Use predict for arrays."
                )
            if value.device == session.device and value.dtype == dtype:
                continue
            # A caller may supply its original FP32 cell with FP32 positions.
            # Promote only the physical cell when the binding requires FP64.
            if (
                name == "cell"
                and value.device == session.device
                and value.dtype == positions == torch.float32
                and dtype == torch.float64
            ):
                return replace(frames, cell=value.double())
            raise ValueError(
                f"Expected {name} with {dtype} on {session.device}, "
                f"got {value.dtype} on {value.device}"
            )
        return frames

    def _run(
        self, frames: AtomicFrames, host: AtomicFrames | None, **inputs: Any
    ) -> Result:
        session = self._session
        if host is None:
            preparation = nullcontext()
            native = bool(self._native_domains) and frames.pbc in self._native_domains
            if native:
                from deepmd.deploy._c_transport import (
                    preparing,
                )

                preparation = preparing(inputs.get("partition"))
            with preparation:
                frames = self._check_geometry(frames)
                if native and (
                    unknown := inputs.keys() - self.input_specs.keys() - {"stable_ids"}
                ):
                    raise TypeError(f"Unknown domain inputs: {sorted(unknown)}")
                if frames.conditions:
                    requirements = self._evaluate.frame_requirements
                    session._check_conditions(frames, requirements)
                    frames.check_condition_rows(requirements.conditions)
        else:
            session._require_open()
        with (
            kernel_target(session.device),
            session._matmul.applied(training=False),
        ):
            if self._reuse_neighbors:
                if inputs.keys() & {"offsets", "source", "image_shifts"}:
                    raise ValueError("Candidate reuse supplies its own neighbor rows")
                offsets = (
                    None
                    if session.deployed
                    else self._evaluate.computation.site_offsets
                )
                if frames.pbc:
                    cell = frames.cell if host is None else host.cell
                    self._validate_search_cell(cell)
                rows = session._neighbors.candidates(frames, host, offsets)
                inputs.update(offsets=rows[0], source=rows[1], image_shifts=rows[2])
            result = self._evaluate(frames, **inputs)
            self.forward_calls += 1
            return result


def _point_blocks(
    evaluate: Prepared, frames: AtomicFrames, periodic: bool, *, adaptive: bool
) -> ModelOutputs:
    """Transfer the atoms once and fill the point axis in its original order."""
    conditions = dict(frames.conditions)
    grid = conditions.pop("grid").values.reshape(frames.nframes, -1, 3)
    session = evaluate._session
    dtypes = evaluate.geometry_dtypes(periodic)
    atoms = device_frames(
        replace(frames, conditions=conditions, point_offsets=None),
        session.device,
        dtypes,
        evaluate.frame_requirements.conditions,
    )

    def block(size: int, start: int) -> tuple[int, ModelOutputs]:
        points = host_tensor(
            grid[:, start : start + size],
            device=session.device,
            dtype=dtypes[0],
        )
        inputs = replace(atoms, conditions={**atoms.conditions, "grid": points})
        return size, evaluate(inputs)

    total = grid.shape[1]
    values = {}
    masks = {}
    start = 0
    if adaptive:
        budget = AutoBatchSize(_POINT_LIMIT, device=session.device, silent=True)
    while start < total:
        limit = min(total - start, _POINT_LIMIT)
        if adaptive:
            size, part = budget.execute(block, start, 1, max_nframes=limit)
            if not size:
                continue
        else:
            size, part = block(limit, start)
        if size == total:
            return part
        segment = slice(start, start + size)
        for name, value in part.items():
            axis = 1 + part.specs[name].axes.index("point")
            if name not in values:
                shape = list(value.shape)
                shape[axis] = total
                values[name] = value.new_empty(shape)
            values[name].narrow(axis, start, size).copy_(value)
            if (mask := part.validity_mask(name)) is not None:
                if name not in masks:
                    masks[name] = mask.new_ones((frames.nframes, total))
                masks[name][:, segment] = mask
        start += size
    return ModelOutputs(values, part.specs, masks)


@dataclass(frozen=True, slots=True, eq=False)
class Session:
    """One selected task, with reusable functions for different output requests.

    A same-device model lends its parameters and buffers. The session isolates
    its evaluation mode and Python attributes while retaining tensor identity.
    A device transfer takes an independent snapshot. Finish outstanding reads
    before updating borrowed tensors in place. Reopen after replacing tensors
    or changing the model definition, device or element order.

    For deployments with multiple coordinate dtypes, ``precision`` is None.
    Use ``Prepared.geometry_dtypes(periodic)`` for the position and cell dtypes.
    """

    selection: TaskSelection | None
    type_map: tuple[str, ...]
    device: torch.device
    precision: torch.dtype | None
    _owner: torch.nn.Module | None = field(repr=False)
    deployed: bool
    source_file: InputFile | None
    reference_columns: Mapping[str, str]
    input_specs: Mapping[str, QuantitySpec]
    output_specs: Mapping[str, QuantitySpec]
    feature_specs: Mapping[str, QuantitySpec]
    _source: torch.nn.Module | Package | None = field(repr=False)
    _resources: ExitStack = field(repr=False)
    _neighbors: Verlet | None = field(repr=False)
    _matmul: MatmulPrecisionPolicy = field(repr=False)
    _settings: PredictionPrecision | None = field(default=None, repr=False)
    _bindings: BoundedCache[tuple[execution.Request, execution.Target], Prepared] = (
        field(default_factory=BoundedCache, repr=False)
    )
    _prepared: WeakSet[Prepared] = field(default_factory=WeakSet, repr=False)
    _digest: str | None = field(default=None, init=False, repr=False)

    @property
    def task(self) -> str | None:
        """Return the formal task name when the source records one."""
        return self.selection.name if self.selection is not None else None

    @property
    def borrowed(self) -> bool:
        """Whether the session reads tensors owned by its caller."""
        return self._owner is not None

    def _require_open(self) -> None:
        if self._source is None:
            raise RuntimeError("The prediction session is closed")
        if self._owner is not None:
            names = tuple(self._owner.get_type_map())
            if names != self.type_map:
                raise ValueError(
                    f"Model type map changed from {self.type_map} to {names}. "
                    "Open a new prediction session."
                )

    def state_digest(self) -> str:
        """Identify the selected task and state across cooperating processes.

        A deployment uses the pinned program identity. Source models use the
        effective definition and persistent tensor values, independent of file
        paths, strides and device indices. This operation reads device state
        on the host. Use it at setup with stable weights. A borrowed model can
        change between calls and therefore cannot reuse a stored digest.
        """
        self._require_open()
        if self._digest is not None:
            return self._digest
        digest = hashlib.sha256()
        identity = (self.task, self.type_map, str(self.precision))
        digest.update(json.dumps(identity).encode())
        if self.deployed:
            digest.update(self._source.info.identity.encode())
        else:
            model = self._source
            digest.update(json.dumps(model.definition, sort_keys=True).encode())
            for name, value in sorted(model.state_dict().items()):
                header = (name, str(value.dtype), tuple(value.shape))
                digest.update(json.dumps(header).encode())
                # Flatten scalar counters before taking a byte view. NumPy
                # can expose the bytes even for a dtype such as bfloat16.
                if value.numel():
                    data = value.detach().reshape(-1).cpu().contiguous()
                    digest.update(data.view(torch.uint8).numpy())
        result = digest.hexdigest()
        if not self.borrowed:
            object.__setattr__(self, "_digest", result)
        return result

    @property
    def cutoff(self) -> float:
        """Outer radius of the local neighborhood in Å."""
        self._require_open()
        if self.deployed:
            return self._source.info.cutoff
        return self._source.get_rcut()

    @property
    def bounded_neighbors(self) -> bool:
        """Whether the physical selection limits neighbors within the cutoff."""
        self._require_open()
        if self.deployed:
            return self._source.info.bounded_neighbors
        from deepmd.dpmodel.composition.evaluation.model import (
            model_uses_bounded_neighbors,
        )

        return model_uses_bounded_neighbors(self._source)

    @property
    def has_virtual_sites(self) -> bool:
        """Whether local geometry includes partners displaced from physical atoms."""
        self._require_open()
        if self.deployed:
            return self._source.info.virtual_scale is not None
        return getattr(self._source, "site_offsets", None) is not None

    @property
    def supports_partial_pbc(self) -> bool:
        """Whether supplied image rows can encode periodicity on a subset of axes."""
        self._require_open()
        if self.deployed:
            return self._source.info.supports_partial_pbc
        return self._source.atomic_model.supports_partial_pbc()

    @property
    def descriptor_dtype(self) -> torch.dtype:
        """Output dtype of the source descriptor at the session input precision."""
        self._require_open()
        if "descriptor" not in self.feature_specs:
            raise ValueError("The session does not provide descriptor features")
        _, dtype = self._source.atomic_model.get_embedding_spec(torch, self.precision)
        return dtype

    @property
    def default_values(self) -> Mapping[str, tuple[float, ...]]:
        """Snapshot the values used for missing conditions, including fixed ones."""
        self._require_open()
        return MappingProxyType(
            {
                name: tuple(default)
                for name in self.input_specs
                if (default := self._condition_default(name)) is not None
            }
        )

    @property
    def _declared_kind(self) -> str | None:
        self._require_open()
        if self.deployed:
            return self._source.info.output_kind
        return getattr(self._source, "output_kind", None)

    @property
    def output_kind(self) -> str:
        """Physical readout of the selected task, independent of its label names."""
        kind = self._declared_kind
        if kind is None:
            raise ValueError("Deployment has no output_kind declaration for testing.")
        return kind

    @property
    def intensive(self) -> bool | None:
        """Whether a property averages contributing sites, if declared."""
        if self.output_kind != "property":
            return None
        if self.deployed:
            return self._source.info.intensive
        from deepmd.dpmodel.composition.evaluation.model import (
            property_intensive,
        )

        return property_intensive(self._source)

    @property
    def selected_types(self) -> tuple[int, ...]:
        """Selected model type indices in prediction order."""
        self._require_open()
        if self.deployed:
            return self._source.info.selected_types
        return tuple(self._source.get_sel_type())

    def close(self) -> None:
        """Release cached bindings and stop accepting new evaluations."""
        # A caller can retain a prepared function beyond cache eviction.
        for prepared in self._prepared:
            prepared._evaluate = None
        self._bindings.clear()
        object.__setattr__(self, "_owner", None)
        object.__setattr__(self, "_source", None)
        object.__setattr__(self, "_neighbors", None)
        self._resources.close()

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @torch.no_grad()
    def type_embeddings(self) -> dict[str, TypeEmbedding]:
        """Return independent snapshots of the learned tables on this device.

        Keys identify model components. Each table records its element order,
        virtual and padding rows, and the fixed prior when present. The values
        include the learned projection of that prior.
        """
        self._require_open()
        if self.deployed:
            raise ValueError("Type embeddings require a source model")
        with kernel_target(self.device), self._matmul.applied(training=False):
            tables = self._source.type_embeddings()
            if not tables:
                raise ValueError("The selected model has no learned type embeddings")
            return {
                name: table._replace(
                    values=table.values.detach().clone(),
                    prior=None if table.prior is None else table.prior.detach().clone(),
                )
                for name, table in tables.items()
            }

    def prepare(
        self,
        *,
        outputs: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        target: execution.Target | None = None,
    ) -> Prepared:
        """Bind one joint request for direct evaluation on the session device."""
        self._require_open()
        if target is None:
            target = execution.Target(self.device)
        if target.device != self.device:
            raise ValueError(
                f"Expected execution on {self.device}, got {target.device}"
            )
        request = execution.Request(
            outputs=_ordered_names(outputs, self.output_specs, "output"),
            features=_ordered_names(features, self.feature_specs, "feature"),
        )
        key = (request, target)
        if key not in self._bindings:
            reuse = self._neighbors is not None and target.layout == "padded"
            if reuse:
                target = replace(target, layout="candidates")
            if self.deployed:
                from deepmd import (
                    deploy,
                )

                evaluate = deploy.load(self._source, request=request, target=target)
            else:
                assert self._settings is not None
                if target.geometry_dtype not in (None, self.precision):
                    raise ValueError(
                        f"Source session requires {self.precision} geometry, "
                        f"got {target.geometry_dtype}"
                    )
                with prediction_scope(self._settings):
                    evaluate = execution.bind(
                        self._source,
                        request,
                        replace(target, geometry_dtype=self.precision),
                    )
            self._bindings[key] = Prepared(
                self,
                evaluate,
                reuse,
                evaluate.native_domains if self.deployed else frozenset(),
            )
            self._prepared.add(self._bindings[key])
        return self._bindings[key]

    def _frame_entries(self) -> tuple[Entry, ...]:
        """Return deployment declarations usable by whole-frame predictions."""
        if not self.deployed:
            return ()
        layout = "padded" if self._neighbors is None else "candidates"
        return tuple(
            entry
            for entry in self._source.info.entries
            if entry.layout == layout and entry.device == self.device.type
        )

    def _analysis_requests(
        self, outputs: tuple[str, ...], periodic: bool
    ) -> Iterator[tuple[str, ...]]:
        """Cover the requested outputs with compatible whole-frame entries."""
        if not self.deployed:
            yield outputs
            return
        entries = [
            entry.output_specs
            for entry in self._frame_entries()
            if (entry.boundary == "periodic") == periodic
        ]
        remaining = outputs
        requests = []
        while remaining:
            groups = (
                tuple(name for name in remaining if name in specs) for specs in entries
            )
            group = max(groups, key=len, default=())
            if not group:
                raise ValueError(
                    f"No whole-frame entry for {remaining} with "
                    f"periodic={periodic} on {self.device}"
                )
            requests.append(group)
            remaining = tuple(name for name in remaining if name not in group)
        if len(requests) > 1:
            dtypes = {
                self.prepare(outputs=group).geometry_dtypes(periodic)
                for group in requests
            }
            if len(dtypes) > 1:
                raise ValueError(
                    f"Incompatible geometry precisions for {requests} "
                    f"with periodic={periodic}"
                )
        yield from requests

    def _check_conditions(
        self, frames: AtomicFrames, requirements: FrameRequirements
    ) -> None:
        # The selected layout can require frame metadata beyond the model's
        # physical conditions, such as the first type before partitioning.
        if frames.conditions and (
            unknown := frames.conditions.keys()
            - self.input_specs.keys()
            - requirements.conditions.keys()
        ):
            raise ValueError(f"Unknown model conditions {sorted(unknown)}")

    def _condition_default(self, name: str) -> Sequence[float] | None:
        """Read only the default needed for missing rows in this call."""
        if self.deployed:
            return self._source.info.default_values.get(name)
        from deepmd.dpmodel.conditions.inputs import (
            frame_default_values,
        )

        if name == "fparam":
            return frame_default_values(self._source.get_default_fparam())
        if name == "charge_spin":
            return self._source.fixed_charge_spin or frame_default_values(
                self._source.get_default_chg_spin()
            )
        return None

    def iter_batches(
        self,
        frames: AtomicFrames,
        *,
        outputs: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        batch_size: BatchSize = "auto",
    ) -> Iterator[tuple[slice, Result]]:
        """Yield each successful frame interval and its device results once."""
        evaluate = self.prepare(outputs=outputs, features=features)
        if batch_size != "auto" and (type(batch_size) is not int or batch_size < 1):
            raise ValueError(
                f"Expected a positive frame count or 'auto', got {batch_size!r}"
            )
        requirements = evaluate.frame_requirements
        self._check_conditions(frames, requirements)
        frames = bind_frames(
            frames, self.type_map, requirements, self._condition_default
        )

        point_inputs = {
            name
            for name in frames.conditions
            if "point" in requirements.conditions[name].axes
        }
        offsets = frames.point_offsets
        points = 0
        if point_inputs and offsets is None:
            points = frames.check_condition_rows(requirements.conditions) or 0
        declaration = self._source.info if self.deployed else self._source
        independent = (
            point_inputs == {"grid"}
            and getattr(declaration, "independent_points", False) is True
            and not features
            and outputs is not None
            and all(
                "point" in self.output_specs[name].axes
                and self.output_specs[name].row_axis is not None
                for name in outputs
            )
        )

        def compute(count: int, start: int) -> tuple[int, Result]:
            selected = (
                frames
                if count == frames.nframes
                else frames.take(
                    slice(start, start + count), conditions=requirements.conditions
                )
            )
            if split_points and (
                points > _POINT_LIMIT or (batch_size == "auto" and count == 1)
            ):
                return count, _point_blocks(
                    evaluate,
                    selected,
                    periodic,
                    adaptive=batch_size == "auto" and count == 1,
                )
            inputs = device_frames(
                selected, self.device, dtypes, requirements.conditions
            )
            return count, evaluate._run(inputs, selected)

        if batch_size == "auto" and evaluate._batch_size is None:
            evaluate._batch_size = AutoBatchSize(device=self.device, silent=True)
        start = 0
        for end, width, periodic in groups(frames):
            dtypes = evaluate.geometry_dtypes(periodic)
            if outputs and any(
                self.output_specs[name].axes.count("atom") == 2 for name in outputs
            ):
                width = max(width, (3 * width) ** 2)
            entry = evaluate._evaluate.entry(periodic) if self.deployed else None
            fixed = entry.frame_count if entry is not None else 0
            split_points = (
                independent
                and not fixed
                and (
                    entry is None
                    or any(slot.name == "grid" for slot in entry.conditions)
                )
            )
            if point_inputs:
                if offsets is not None:
                    points = int(offsets[start + 1] - offsets[start])
                if not points and "grid" in point_inputs:
                    raise ValueError(f"Frame {start} requires at least one query point")
                width += min(points, _POINT_LIMIT) if split_points else points
            if fixed and (
                (end - start) % fixed or (batch_size != "auto" and batch_size < fixed)
            ):
                raise ValueError(
                    f"Deployment requires batches of {fixed} frames, got "
                    f"{end - start} frames with batch_size={batch_size!r}"
                )
            while start < end:
                if fixed:
                    count, result = compute(fixed, start)
                elif batch_size == "auto":
                    try:
                        count, result = evaluate._batch_size.execute(
                            compute, start, width, max_nframes=end - start
                        )
                    except OutOfMemoryError as error:
                        raise OutOfMemoryError(
                            f"Frame {start} on {self.device} for outputs={outputs}, "
                            f"features={features}: {error}"
                        ) from error
                    if not count:
                        continue
                else:
                    count, result = compute(min(batch_size, end - start), start)
                yield slice(start, start + count), result
                del result
                start += count

    def predict(
        self,
        frames: AtomicFrames,
        *,
        outputs: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        batch_size: BatchSize = "auto",
    ) -> Result:
        """Return named NumPy results in the input frame and atom order.

        Request at least one output or feature. When both are requested,
        the two mappings are available separately as outputs and features.
        Manual batch sizes count whole frames. Automatic batching retries
        only uncommitted frames after a recoverable allocation failure.
        """
        physical = HostResults(frames)
        joint = outputs is not None and features is not None
        if joint:
            representations = HostResults(frames)
        for rows, batch in self.iter_batches(
            frames, outputs=outputs, features=features, batch_size=batch_size
        ):
            if joint:
                physical.put(rows, batch.outputs)
                representations.put(rows, batch.features)
            else:
                physical.put(rows, batch)
            del batch
        if joint:
            return Prediction(physical.result(), representations.result())
        return physical.result()


@torch.inference_mode(False)
def open_session(
    source: str | os.PathLike[str] | torch.nn.Module | checkpoint.Checkpoint | Package,
    *,
    task: str | None = None,
    device: str | torch.device | None = None,
    neighbor_skin: float = 0.0,
    expected: str | None = None,
) -> Session:
    """Select a task from a local checkpoint, a live model or a deployment.

    A named checkpoint requires an explicit task or a unique Default.
    An in-memory model already represents a selected task. A session on
    the same device borrows it without modifying its mode or parameters.
    For a deployment, expected pins the generation to a known identity.
    A positive neighbor_skin in Å enables reuse of covered atomic candidate
    rows. It requires a local model or a deployment accepting candidate rows.
    """
    if task is not None and (not isinstance(task, str) or not task.strip()):
        raise ValueError(f"Expected a task name, got {task!r}")
    if not math.isfinite(neighbor_skin) or neighbor_skin < 0:
        raise ValueError("neighbor_skin must be finite and nonnegative")
    if isinstance(source, (str, os.PathLike)):
        path = resolve_model_path(source)
        if logs := log_destinations():
            check_output_paths(logs, [path])
        if path.endswith(".pt"):
            from deepmd import (
                checkpoint,
            )

            source = checkpoint.read(path)
        else:
            source = path
    if not isinstance(source, (str, Package)):
        if expected is not None:
            raise ValueError("A deployment identity requires a .pt2 archive")
        return _open_model(source, task, device, neighbor_skin)

    with ExitStack() as resources:
        if isinstance(source, str):
            source = resources.enter_context(open_package(source, expected=expected))
        info = source.info
        if neighbor_skin and info.virtual_scale is not None:
            raise ValueError(
                "Deployment candidate reuse requires a program without virtual sites"
            )
        if expected is not None and expected != info.identity:
            raise ValueError(f"Expected deployment {expected!r}, got {info.identity!r}")
        if task is not None and task != info.task:
            raise ValueError(f"Expected deployment task {info.task!r}, got {task!r}")
        devices = {entry.device for entry in info.entries}
        if device is None and "DEVICE" not in os.environ and devices == {"cpu"}:
            device = "cpu"
        target = resolve_device(device)
        if target.type not in devices:
            raise ValueError(
                f"No deployment entry for {target}. Available devices: {sorted(devices)}"
            )
        dtypes = {entry.inputs[0].dtype for entry in info.entries}
        return Session(
            selection=TaskSelection.fixed(info.task),
            type_map=info.type_map,
            device=target,
            precision=getattr(torch, dtypes.pop()) if len(dtypes) == 1 else None,
            _owner=None,
            deployed=True,
            source_file=source.source_file,
            reference_columns=MappingProxyType(info.reference_columns),
            input_specs=MappingProxyType(info.input_specs),
            output_specs=MappingProxyType(info.output_specs),
            feature_specs=MappingProxyType({}),
            _source=source,
            _matmul=MatmulPrecisionPolicy(
                False, device=target, eval_precision="highest"
            ),
            _neighbors=Verlet(info.cutoff, neighbor_skin) if neighbor_skin else None,
            _resources=resources.pop_all(),
        )


def _open_model(
    source: checkpoint.Checkpoint | torch.nn.Module,
    task: str | None,
    device: str | torch.device | None,
    neighbor_skin: float,
) -> Session:
    owner = None
    file = getattr(source, "source_file", None)
    if not isinstance(source, torch.nn.Module):
        from deepmd import (
            checkpoint,
        )

        if not isinstance(source, checkpoint.Checkpoint):
            raise TypeError(
                f"Expected a model or deployment, got {type(source).__name__}"
            )
        name = source.tasks.resolve(task)
        selection = (
            TaskSelection(name, task)
            if name is not None
            else TaskSelection.fixed(source.definition.get("task"))
        )
        settings = prediction_precision(device)
        target = settings.device
        with (
            kernel_target(target),
            parameter_placement(torch.device("cpu")),
            torch.random.fork_rng(devices=[]),
        ):
            model = source.restore(name).eval()
            require_state_dtypes(model, target)
            model.to(target)
    else:
        selected = getattr(source, "definition", {}).get("task")
        if task is not None and task != selected:
            raise ValueError(f"The supplied model has task {selected!r}, got {task!r}")
        selection = TaskSelection.fixed(selected)
        states = {t.device for t in chain(source.parameters(), source.buffers())}
        if device is None and "DEVICE" not in os.environ and len(states) == 1:
            device = next(iter(states))
        settings = prediction_precision(device)
        target = settings.device
        require_state_dtypes(source, target)
        if states.difference({target}):
            model = deepcopy(source).to(target).eval()
        else:
            owner = source
            # Charge defaults are mutable model state stored as lists alongside
            # tensor buffers. A borrower observes in-place edits to either.
            defaults = (
                values
                for module in source.modules()
                if (values := getattr(module, "default_chg_spin", None)) is not None
            )
            state = chain(source.parameters(), source.buffers(), defaults)
            model = deepcopy(source, {id(value): value for value in state}).eval()

    if neighbor_skin and not hasattr(model, "get_rcut"):
        raise ValueError("Neighbor reuse requires a model with a local cutoff")
    return Session(
        selection=selection,
        type_map=tuple(model.get_type_map()),
        device=target,
        precision=settings.dtype,
        _owner=owner,
        deployed=False,
        source_file=file,
        reference_columns=MappingProxyType(getattr(model, "reference_columns", {})),
        input_specs=MappingProxyType(model.input_specs),
        output_specs=MappingProxyType(model.output_specs),
        feature_specs=MappingProxyType(model.feature_specs),
        _source=model,
        _resources=ExitStack(),
        _neighbors=Verlet(model.get_rcut(), neighbor_skin) if neighbor_skin else None,
        _matmul=MatmulPrecisionPolicy(
            False, device=target, eval_precision=settings.matmul_precision
        ),
        _settings=settings,
    )
