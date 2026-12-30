# SPDX-License-Identifier: LGPL-3.0-or-later
"""Persistent graph execution and optional CUDA replay."""

from __future__ import (
    annotations,
)

import math
from contextvars import (
    ContextVar,
)
from dataclasses import (
    dataclass,
)
from enum import (
    IntEnum,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
)

import numpy as np
import torch
from torch.utils._python_dispatch import (
    TorchDispatchMode,
)

from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    PME_MESH,
    MeshGrid,
    NeighborGraph,
    check_periodic_cells,
    flatten_topologies,
    mesh_dims_of_cells,
)
from deepmd.dpmodel.neighbor.graph.pair_graph import (
    empty_pair_graph,
)
from deepmd.dpmodel.neighbor.graph.reciprocal_graph import (
    _volume,
    mesh_grid_of_dims,
)
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.infer.loader import (
    BoxedGraph,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
    CanonicalGraph,
    canonical_index_bytes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.infer.batch_size import (
        AutoBatchSize,
    )


class GraphSource(Protocol):
    """Device-resident geometry producer with a bounded edge axis."""

    count: torch.Tensor
    positions: torch.Tensor
    generation: object
    capacity: int

    def live_count(self) -> int: ...

    def compact(
        self,
        with_source_csr: bool,
        *,
        canonical: bool,
        dtype: torch.dtype,
        capacity: int,
        count_out: torch.Tensor | None = None,
    ) -> CanonicalGraph | NeighborGraph: ...


class _Tally(IntEnum):
    """Native LocalNodeExtent reduction and derivative scope."""

    FORCES = 0
    GLOBAL = 1
    ATOMIC = 2
    ENERGY_ONLY = 3


@dataclass(frozen=True)
class GraphRequest:
    """Resolve the axes and derivative work of a set of public graph outputs."""

    keys: tuple[str, ...]
    requested: frozenset[str]
    frame_keys: frozenset[str]
    tally: _Tally
    tensor_derivatives: tuple[str, ...]

    @classmethod
    def select(
        cls,
        keys: tuple[str, ...],
        fields: dict[str, OutputVariableDef],
    ) -> GraphRequest:
        """Bind a request to the model's physical output definitions."""
        frame_keys = frozenset(key for key in keys if not fields[key].is_node_output())
        categories = {fields[key].category for key in keys}
        if OutputVariableCategory.DERV_C in categories:
            tally = _Tally.ATOMIC
        elif OutputVariableCategory.DERV_C_REDU in categories:
            tally = _Tally.GLOBAL
        elif categories.intersection(
            (OutputVariableCategory.DERV_R, OutputVariableCategory.DERV_R_MAG)
        ):
            tally = _Tally.FORCES
        else:
            tally = _Tally.ENERGY_ONLY
        tensor_derivatives = tuple(
            key
            for key in keys
            if fields[key].category
            in (OutputVariableCategory.DERV_R, OutputVariableCategory.DERV_C)
            and len(fields[key].shape) > 1
        )
        return cls(keys, frozenset(keys), frame_keys, tally, tensor_derivatives)

    @property
    def atomic_virial(self) -> bool:
        return self.tally == _Tally.ATOMIC

    def evaluate(
        self,
        program: Callable[..., dict[str, torch.Tensor]],
        inputs: tuple,
        *,
        eager: bool,
        bind_tally: bool = False,
        batch_size: AutoBatchSize | None = None,
    ) -> dict[str, torch.Tensor]:
        """Limit live derivatives without changing an exported program's ABI."""
        if eager:
            with torch.set_grad_enabled(self.tally != _Tally.ENERGY_ONLY):
                return program(
                    *inputs,
                    request=self.requested,
                    do_atomic_virial=self.atomic_virial,
                )
        if not bind_tally or (self.atomic_virial and batch_size is None):
            return program(*inputs)

        # Complete canonical frames share one count tensor for n_node and
        # n_local. The fused operator looks up its request by that address.
        types, _, local = inputs[:3]
        assert types is not None and local is not None
        # Without a source transpose, the native default already stops at
        # the frame virial. Automatic batching still needs workspace feedback.
        if batch_size is None and self.tally is _Tally.GLOBAL:
            source_ptr = inputs[6]
            assert source_ptr is not None
            if source_ptr.numel() != types.numel() + 1:
                return program(*inputs)
        result: dict[str, torch.Tensor]

        def submit(checkpoint: bool) -> None:
            nonlocal result
            result = program(*inputs)

        token = _submission.set(submit)
        try:
            fraction = _session_type().submit(local, types.numel(), int(self.tally))
        finally:
            _submission.reset(token)
        if batch_size is not None:
            batch_size.observe_workspace(fraction)
        return result


# Direct calls, warmup and capture enter Python. Replay runs on the device.
# The context belongs to the submitting thread and holds no model between calls.
_submission: ContextVar[Callable[[bool], None]] = ContextVar("graph_submission")


@cache
def _session_type() -> Any:
    @torch.library.impl("deepmd::_graph_submit", "CUDA")
    def submit(n_local: torch.Tensor, checkpoint: bool) -> None:
        _submission.get()(checkpoint)

    return torch.classes.deepmd.GraphSession


def graph_inputs(
    graph: NeighborGraph,
    inputs: GraphInputs,
    tail: tuple[torch.Tensor | None, ...],
    *,
    eager: bool,
) -> tuple:
    """Keep the named graph live until the boundary of an exported program."""
    if eager:
        return (graph, inputs, *tail)
    return (*inputs.tensor_args(magnetic=inputs.spin is not None), *tail)


def full_graph_inputs(
    graph: CanonicalGraph | NeighborGraph,
    *,
    types: torch.Tensor,
    spin: torch.Tensor | None,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    tail: tuple[torch.Tensor | None, ...],
    eager: bool,
) -> tuple:
    """Bind a complete neighborhood to its staged frame and node conditions."""
    if isinstance(graph, NeighborGraph):
        inputs = GraphInputs.from_graph(
            graph,
            types,
            n_local=graph.n_local,
            spin=spin,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
        )
        return graph_inputs(graph, inputs, tail, eager=eager)
    return (
        types,
        graph.n_node,
        graph.n_local,
        canonical_index_bytes(graph.source),
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        *(value for value in (spin, charge_spin) if value is not None),
        *tail,
    )


class _CaptureProbe(TorchDispatchMode):
    """Detect data-dependent operations during the normal AOTI warmup.

    Even for a fixed input layout, compact attention pairs and block-specific
    cutoffs can read a size from the device. Their launches depend on values
    that vary between steps. The probe runs once, outside stream capture.
    """

    def __init__(self, mesh: tuple[int, int, int] | None) -> None:
        super().__init__()
        self.mesh = mesh
        self.replayable = True

    def _mesh_view(self, func: Any, args: tuple) -> bool:
        # The FFT implementation collapses the batch axes of a complex
        # volume and restores them after the transform. The spatial axes
        # and element count remain fixed by the input layout.
        return (
            self.mesh is not None
            and func
            in (torch.ops.aten.resize_.default, torch.ops.aten.as_strided_.default)
            and args[0].is_complex()
            and args[0].shape[-3:] == self.mesh
            and tuple(args[1][-3:]) == self.mesh
            and math.prod(args[1]) == args[0].numel()
        )

    def __torch_dispatch__(
        self, func: Any, types: tuple, args: tuple = (), kwargs: dict | None = None
    ) -> Any:
        # AOTI can dispatch the resize of a data-dependent result without
        # exposing its producing operation to the Python dispatcher.
        tags = func.tags
        if (
            torch.Tag.dynamic_output_shape in tags
            or torch.Tag.data_dependent_output in tags
            or (torch.Tag.inplace_view in tags and not self._mesh_view(func, args))
        ):
            self.replayable = False
        return func(*args, **(kwargs or {}))


class GraphSession:
    """Keep the device inputs and host outputs of a packed CUDA graph."""

    def __init__(
        self,
        runner: Callable[..., dict[str, torch.Tensor]],
        metadata: dict[str, Any],
        device: torch.device,
        *,
        device_outputs: bool = False,
        eager: bool = False,
    ) -> None:
        self.device_outputs = device_outputs
        self._eager = eager
        self.runner = runner
        self.device = device
        self._canonical = metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        self._profile = metadata.get("canonical_checkpoint", {})
        self._topologies = tuple(metadata.get("topologies", ()))
        self._spacing = (
            metadata["topology_params"][PME_MESH]["spacing"]
            if PME_MESH in self._topologies
            else None
        )
        self._cell: torch.Tensor | None = None
        self._mesh: tuple[tuple[int, int, int], ...] | None = None
        self._grid: MeshGrid | None = None
        self._grid_inputs: tuple[torch.Tensor, ...] = ()
        self._replayable: bool | None = (
            None if isinstance(runner, BoxedGraph) else False
        )
        self._inputs: dict[str, torch.Tensor] = {}
        self._borrowed: dict[str, tuple[torch.Size, int]] = {}
        self._bindings: tuple[GraphSource, Callable] | None = None
        self._stream: torch.cuda.Stream | None = None
        self._types: np.ndarray | None = None
        self._types_version: object | None = None
        self._outputs: dict[str, torch.Tensor] = {}
        self._condition: np.ndarray | None = None
        self._condition_tensor: torch.Tensor | None = None
        self._epoch = 0
        self._generation: object | None = None
        self._layout = None
        self._engine = None
        self._live = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)
        self._capacity = 0
        self._stable_steps = 0

    def stage_device_types(self, types: torch.Tensor) -> torch.Tensor:
        """Order the next device submission before reusing any input buffers."""
        stream = torch.cuda.current_stream(self.device)
        if self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
            # The wait orders writes; the allocator also needs to know which
            # stream may still be using a buffer when the session releases it.
            for buffer in self._inputs.values():
                buffer.record_stream(stream)
            if self._condition_tensor is not None:
                self._condition_tensor.record_stream(stream)
            for buffer in self._grid_inputs:
                buffer.record_stream(stream)
        self._stream = stream
        self.types = self.upload("types", types)
        return self.types

    def stage_types(self, types: np.ndarray, version: object | None) -> torch.Tensor:
        """Refresh the species binding when any node type changes."""
        if version is not None and version is self._types_version:
            return self.types
        if self._types is None or not np.array_equal(self._types, types):
            self.invalidate()
            self._types = types.copy()
            self.types = torch.as_tensor(types, dtype=torch.int64, device=self.device)
        self._types_version = version
        return self.types

    def upload(
        self,
        name: str,
        value: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        borrow: bool = False,
    ) -> torch.Tensor:
        """Stage a mutable input, optionally borrowing a native contiguous buffer."""
        if value.requires_grad:
            value = value.detach()
        dtype = dtype or value.dtype
        buffer = self._inputs.get(name)
        if buffer is not None and (
            buffer.shape != value.shape or buffer.dtype != dtype
        ):
            buffer = None
        if self._stream is not None and value.is_cuda:
            value.record_stream(self._stream)
            if (
                borrow
                and buffer is None
                and value.dtype == dtype
                and value.is_contiguous()
            ):
                # A fixed layout can replay directly while the producer retains
                # its storage. Once that address changes, bind an owned buffer
                # for the layout and copy the current values on every submission.
                address = (value.shape, value.data_ptr())
                prior = self._borrowed.get(name, address)
                if not self._replayable or prior[0] != address[0] or prior == address:
                    self._borrowed[name] = address
                    self._inputs.pop(name, None)
                    return value
        if buffer is None:
            self._borrowed.pop(name, None)
            buffer = torch.empty_like(
                value,
                device=self.device,
                dtype=dtype,
                memory_format=torch.contiguous_format,
            )
            self._inputs[name] = buffer
            self._layout = None
        return buffer.copy_(value, non_blocking=True)

    def invalidate(self) -> None:
        """Retire captured constants and compact species tables before refolding."""
        self._engine = None
        self._bindings = None
        self._outputs.clear()
        self._layout = None

    def release(self) -> None:
        """Release device storage before an independent or batched evaluation."""
        # An uncaptured kernel can still be reading the mapped host lattice.
        if self._canonical and self._cell is not None and self._stream is not None:
            self._stream.synchronize()
        self.invalidate()
        self._cell = None
        self._mesh = None
        self._grid = None
        self._grid_inputs = ()
        self._inputs.clear()
        self._borrowed.clear()
        self._stream = None
        self._generation = None
        self._capacity = 0
        self._types_version = None
        self._types = None
        self.types = None
        self._condition_tensor = None
        self._condition = None

    def long_range_cell(self, frames: int, cells: np.ndarray | None) -> torch.Tensor:
        """Bind a complete host snapshot after the preceding submission finishes.

        The scalar PME operator plans each frame separately. The sequence of
        per-frame dimensions also determines the shared grid of a batched
        operator. A change of periodicity switches the device algorithm.
        """
        box = self._cell
        if box is not None and box.shape[0] == frames:
            if cells is None and self._mesh is None:
                return box
            if (
                cells is not None
                and self._mesh is not None
                and np.array_equal(box.numpy(), cells)
            ):
                return box
        mesh = None
        if cells is not None:
            cells = np.asarray(cells, dtype=np.float64)
            check_periodic_cells(cells)
            mesh = tuple(mesh_dims_of_cells(h, self._spacing) for h in cells)
        if self._stream is not None and box is not None:
            # The mapped host memory is outside the CUDA allocator. A stream
            # wait alone does not order an overwrite issued by the host.
            self._stream.synchronize()
        if box is None or box.shape[0] != frames:
            box = torch.empty(
                (frames, 9), dtype=torch.float64, device="cpu", pin_memory=True
            )
            self._cell = box
            self._layout = None
        if cells is None:
            box.zero_()
        else:
            np.copyto(box.numpy(), cells)
        if mesh != self._mesh:
            # The field workspace and its FFT plans belong to this mesh.
            self.invalidate()
            self._mesh = mesh
        return box

    def mesh_inputs(
        self, coord: torch.Tensor, cells: np.ndarray | None, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...] | None:
        """Bind a shared periodic mesh without reading the device lattice back.

        Only coordinates, cells and volumes vary while the mesh is unchanged.
        The ordinary graph chooses one grid for all frames in the precision
        of its input vectors. The all-pairs topology carries guards only.
        """
        if cells is None or self._spacing is None:
            self._grid = None
            self._grid_inputs = ()
            return None
        if coord.dtype != dtype:
            coord = self.upload("mesh_coord", coord, dtype=dtype)
        cells = np.asarray(
            cells, dtype=np.float32 if dtype == torch.float32 else np.float64
        )
        grid = self._grid
        changed = self._cell is None or not np.array_equal(self._cell.numpy(), cells)
        if changed:
            check_periodic_cells(cells)
            dims = mesh_dims_of_cells(cells, self._spacing)
            self._cell = torch.from_numpy(cells.copy())
            if self._mesh != (dims,) or (
                grid is not None and len(grid.box) != len(cells)
            ):
                self._mesh = (dims,)
                grid = None
        if grid is None or grid.coord.data_ptr() != coord.data_ptr():
            box = self.upload("mesh_box", self._cell.view(-1, 3, 3))
            mask = torch.ones(len(box), dtype=torch.bool, device=self.device)
            grid = mesh_grid_of_dims(box, coord, self._mesh[0], mask)
            self._grid = grid
            self._grid_inputs = flatten_topologies(
                {
                    name: empty_pair_graph(coord) if name == ALL_PAIRS else grid
                    for name in self._topologies
                }
            )
            self._layout = None
        elif changed:
            grid.box.copy_(self._cell.view(-1, 3, 3), non_blocking=True)
            grid.volume.copy_(_volume(grid.box))
        return self._grid_inputs

    def condition(
        self, nframes: int, value: np.ndarray, build: Callable[[], torch.Tensor | None]
    ) -> torch.Tensor | None:
        """Cache validated electronic inputs for the current frames."""
        if (
            self._condition_tensor is None
            or self._condition_tensor.shape[0] != nframes
            or not np.array_equal(value, self._condition)
        ):
            condition = build()
            if (
                condition is not None
                and self._condition_tensor is not None
                and condition.shape == self._condition_tensor.shape
            ):
                self._condition_tensor.copy_(condition)
            else:
                self._condition_tensor = condition
                self._layout = None
            self._condition = np.array(value, copy=True)
        return self._condition_tensor

    @property
    def _stable_inputs(self) -> bool:
        """Dynamic all-pairs and explicit reciprocal lists require a direct call."""
        return self._canonical or not self._topologies or self._grid is not None

    def _evaluate(
        self,
        program: Callable[..., dict[str, torch.Tensor]],
        graph: CanonicalGraph | NeighborGraph,
        bind: Callable[[CanonicalGraph | NeighborGraph], tuple],
        request: GraphRequest,
    ) -> None:
        inputs = bind(graph)
        if self._replayable is None and self._stable_inputs:
            mesh = self._mesh[0] if self._grid is not None else None
            with _CaptureProbe(mesh) as probe:
                results = request.evaluate(program, inputs, eager=self._eager)
            self._replayable = probe.replayable
        else:
            results = request.evaluate(program, inputs, eager=self._eager)
        if self.device_outputs:
            self._outputs = {
                key: results[key].detach()
                for key in request.keys
                if results.get(key) is not None
            }
            return
        for key in request.keys:
            value = results.get(key)
            if value is None:
                self._outputs.pop(key, None)
                continue
            buf = self._outputs.get(key)
            if buf is None or buf.shape != value.shape or buf.dtype != value.dtype:
                buf = torch.empty_like(value, device="cpu", pin_memory=True)
                self._outputs[key] = buf
            buf.copy_(value.detach(), non_blocking=True)

    @staticmethod
    def _edge_extent(live: int, capacity: int) -> int:
        """Keep the padded forward near its live size, even after a small overflow."""
        return min(capacity, live + max(live // 16, 256))

    def run(
        self,
        pairs: GraphSource,
        bind: Callable[[CanonicalGraph | NeighborGraph], tuple],
        edge_dtype: torch.dtype,
        source_csr: bool,
        request: GraphRequest,
    ) -> dict[str, np.ndarray] | dict[str, torch.Tensor]:
        """Run a packed batch and retire an overflowing speculative result."""
        if self._generation != pairs.generation:
            self._stable_steps = 0 if self._generation is not None else 1
            self._generation = pairs.generation
            self._capacity = self._edge_extent(pairs.live_count(), pairs.capacity)
        else:
            self._stable_steps += 1
        if self._engine is None and isinstance(self.runner, BoxedGraph):
            self._engine = _session_type()(
                [] if self._types is None else np.unique(self._types).tolist(),
                self._profile,
            )
            self._layout = None

        replayable = self._stable_inputs and (
            not self.device_outputs or self._stable_steps >= 1
        )

        def submit(checkpoint: bool) -> None:
            # The engine retires the previous graph before invoking this
            # callback. Retain its inputs until then, even across a resize.
            self._bindings = (pairs, bind) if self._replayable and replayable else None
            graph = pairs.compact(
                source_csr,
                canonical=self._canonical,
                dtype=edge_dtype,
                capacity=self._capacity,
                count_out=self._live,
            )
            program = self.runner
            if checkpoint:
                assert isinstance(program, BoxedGraph)
                program = program.checkpoint
            self._evaluate(program, graph, bind, request)

        token = _submission.set(submit)
        try:
            while True:
                if self._engine is None:
                    submit(False)
                else:
                    layout = (
                        pairs.generation,
                        source_csr,
                        request,
                        self._capacity,
                    )
                    if layout != self._layout:
                        if not self.device_outputs:
                            self._outputs.clear()
                        self._epoch += 1
                        self._layout = layout
                    self._engine.run(
                        pairs.count,
                        len(self.types),
                        self._capacity,
                        self._epoch,
                        int(request.tally),
                        replayable and self._replayable is not False,
                    )
                if not self.device_outputs or self._capacity < pairs.capacity:
                    torch.cuda.current_stream(self.device).synchronize()
                if self._capacity >= pairs.capacity:
                    break
                live = int(self._live)
                if live <= self._capacity:
                    break
                self._capacity = self._edge_extent(live, pairs.capacity)
        finally:
            _submission.reset(token)
        if self.device_outputs:
            # The replay event covers the launch, not subsequent reads of its
            # output storage. Clones can outlive both the layout and the graph.
            stream = torch.cuda.current_stream(self.device)
            for value in self._outputs.values():
                value.record_stream(stream)
            return {key: value.clone() for key, value in self._outputs.items()}
        return {
            key: self._outputs[key].numpy().copy()
            for key in request.keys
            if key in self._outputs
        }
