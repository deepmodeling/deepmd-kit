# SPDX-License-Identifier: LGPL-3.0-or-later
"""Persistent graph execution and optional CUDA replay."""

from __future__ import (
    annotations,
)

import math
from contextlib import (
    nullcontext,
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
    mesh_grid_of_dims,
)
from deepmd.dpmodel.neighbor.region import (
    cell_volume,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.runtime.submission import (
    GraphSubmission,
    graph_session_type,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    GraphProgram,
    GraphRequest,
    LiveGraph,
    invoke_program,
    matmul_scope,
    native_tally,
    submit_program,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )
    from deepmd.execution.programs.layout import (
        CanonicalInputs,
    )


class GraphSource(Protocol):
    """Device-resident geometry producer with a bounded edge axis.

    Each frame stores its owned prefix followed by halo rows. The total
    node count sets the graph size. The owned count selects energy rows.
    """

    n_node: torch.Tensor
    n_local: torch.Tensor
    generation: object
    capacity: int

    def initial_edge_count(self) -> int:
        """Estimate the edge extent before the first compaction.

        A Verlet shell reports the current live count. A matrix search uses
        its capacity as an upper bound to avoid reading a device count.
        """
        ...

    def compact(
        self,
        with_source_csr: bool,
        *,
        canonical: bool,
        dtype: torch.dtype,
        capacity: int,
        count_out: torch.Tensor | None = None,
    ) -> CanonicalGraph | NeighborGraph: ...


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
        dynamic = torch.Tag.dynamic_output_shape in tags
        if func is torch.ops.aten.index.Tensor:
            # Integer indices select a fixed number of entries. Mask indices
            # select as many entries as there are true values in the mask.
            dynamic = any(
                index is not None and index.dtype not in (torch.int32, torch.int64)
                for index in args[1]
            )
        if (
            dynamic
            or torch.Tag.data_dependent_output in tags
            or (torch.Tag.inplace_view in tags and not self._mesh_view(func, args))
        ):
            self.replayable = False
        return func(*args, **(kwargs or {}))


class GraphSession:
    """Keep the device inputs and host outputs of a packed CUDA graph."""

    _engine: Any = None

    def __init__(
        self,
        runner: GraphProgram,
        metadata: dict[str, Any],
        device: torch.device,
        *,
        precision: MatmulPrecisionPolicy | None = None,
        device_outputs: bool = False,
        bind_tally: bool = False,
    ) -> None:
        self.device_outputs = device_outputs
        self.runner = runner
        self.device = device
        self.precision = (
            MatmulPrecisionPolicy(False, device=device)
            if precision is None
            else precision
        )
        self._bind_tally = bind_tally
        self._canonical = metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        self._profile = metadata.get("canonical_checkpoint", {})
        self._topologies = tuple(metadata.get("topologies", ()))
        self._spacing: float | None = None
        self._cell: torch.Tensor | None = None
        self._mesh: tuple[tuple[int, int, int], ...] | None = None
        self._grid: MeshGrid | None = None
        self._grid_inputs: dict[str, Topology] = {}
        self._native = isinstance(runner, BoxedGraph) or (
            isinstance(runner, LiveGraph) and runner.route is not None
        )
        self._replayable: bool | None = None if self._native else False
        self._inputs: dict[str, torch.Tensor] = {}
        self._borrowed: dict[str, tuple[torch.Size, int]] = {}
        self._bindings: tuple[GraphSource, Callable] | None = None
        self._stream: torch.cuda.Stream | None = None
        self._types: np.ndarray | None = None
        self.types: torch.Tensor | None = None
        self._outputs: dict[str, torch.Tensor] = {}
        self._host_outputs: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
        self._condition: np.ndarray | None = None
        self._default_row: torch.Tensor | None = None
        self._epoch = 0
        self._generation: object | None = None
        self._layout = None
        self._live = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)
        self._capacity = 0
        self._stable_steps = 0

    def __del__(self) -> None:
        if self._engine is not None:
            self.release()

    def _bind_stream(self) -> torch.cuda.Stream:
        """Order staged buffers on the active CUDA stream."""
        stream = torch.cuda.current_stream(self.device.index)
        if self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
            # The wait orders writes; the allocator also needs to know which
            # stream may still be using a buffer when the session releases it.
            if self.types is not None:
                self.types.record_stream(stream)
            for buffer in self._inputs.values():
                buffer.record_stream(stream)
            for buffer in flatten_topologies(self._grid_inputs):
                buffer.record_stream(stream)
        self._stream = stream
        return stream

    def frame_counts(self, name: str, frames: int) -> torch.Tensor:
        """Keep a stable address for each count vector read by a captured graph."""
        counts = self._inputs.get(name)
        if counts is None or counts.numel() != frames:
            counts = self._inputs[name] = torch.empty(
                frames, dtype=torch.int64, device=self.device
            )
            self._layout = None
        return counts

    def stage_device_batch(
        self, types: torch.Tensor, offsets: torch.Tensor, n_local: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bind species and per-frame counts before staging the remaining inputs."""
        stream = self._bind_stream()
        self.types = self.upload("types", types)
        # The producer can release its offsets as soon as the call returns.
        # Read them on this stream directly into the graph's fixed count buffer.
        offsets.record_stream(stream)
        frames = offsets.numel() - 1
        counts = self.frame_counts("n_node", frames)
        torch.diff(offsets, out=counts)
        owned = (
            counts
            if n_local is None
            else self.frame_counts("n_local", frames).fill_(n_local)
        )
        return self.types, counts, owned

    def stage_types(self, types: np.ndarray) -> torch.Tensor:
        """Refresh the species binding when any node type changes."""
        self._bind_stream()
        if self._types is None or not np.array_equal(self._types, types):
            self.invalidate()
            self._types = np.array(types, dtype=np.int64, order="C", copy=True)
            self.types = torch.as_tensor(self._types, device=self.device)
        assert self.types is not None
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
                    if self._inputs.pop(name, None) is not None:
                        self._layout = None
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
        # A direct warmup may still be reading constants on a different stream
        # even when no graph or workspace needs to be retired.
        if self._stream is not None:
            self._bind_stream()
        self._outputs.clear()
        if self._engine is not None:
            # Capture callbacks need the GIL. Retire native storage inside
            # a TorchBind call, which releases the GIL while waiting.
            self._engine.release()
            self._engine = None
        self._bindings = None
        self._host_outputs.clear()
        self._layout = None

    def release(self) -> None:
        """Release device storage before an independent or batched evaluation."""
        if GraphSubmission.defer_release(self.release):
            return
        # An uncaptured kernel can still be reading the mapped host lattice.
        if self._canonical and self._cell is not None and self._stream is not None:
            self._stream.synchronize()
        self.invalidate()
        self._spacing = None
        self._cell = None
        self._mesh = None
        self._grid = None
        self._grid_inputs = {}
        self._inputs.clear()
        self._borrowed.clear()
        self._stream = None
        self._generation = None
        self._capacity = 0
        self._stable_steps = 0
        self._types = None
        self.types = None
        self._condition = None
        self._default_row = None

    def long_range_cell(
        self, frames: int, cells: np.ndarray | None, spacing: float | None
    ) -> torch.Tensor:
        """Bind a complete host snapshot after the preceding submission finishes.

        The scalar PME operator plans each frame separately. The sequence of
        per-frame dimensions also determines the shared grid of a batched
        operator. A change of periodicity switches the device algorithm.
        """
        box = self._cell
        if spacing == self._spacing and box is not None and box.shape[0] == frames:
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
            mesh = tuple(mesh_dims_of_cells(h, spacing) for h in cells)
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
        if mesh != self._mesh or spacing != self._spacing:
            self._spacing = spacing
            # The field workspace and its FFT plans belong to this mesh.
            self.invalidate()
            self._mesh = mesh
        return box

    def mesh_inputs(
        self,
        coord: torch.Tensor,
        cells: np.ndarray | None,
        dtype: torch.dtype,
        spacing: float,
    ) -> dict[str, Topology] | None:
        """Bind a shared periodic mesh without reading the device lattice back.

        Only coordinates, cells and volumes vary while the mesh is unchanged.
        The ordinary graph chooses one grid for all frames from the original
        cells. The all-pairs topology carries guards only.
        """
        if cells is None:
            if self._grid is not None:
                # The neighbor buffers can keep the same addresses when a
                # periodic batch switches to a dynamic all-pairs evaluation.
                self._grid = None
                self._grid_inputs = {}
                self._layout = None
            return None
        if coord.dtype != dtype:
            coord = self.upload("mesh_coord", coord, dtype=dtype)
        cells = np.asarray(cells, dtype=np.float64)
        grid = self._grid
        changed = (
            self._cell is None
            or self._spacing != spacing
            or not np.array_equal(self._cell.numpy(), cells)
        )
        if changed:
            check_periodic_cells(cells)
            dims = mesh_dims_of_cells(cells, spacing)
            self._spacing = spacing
            self._cell = torch.from_numpy(cells.copy())
            if self._mesh != (dims,) or (
                grid is not None and len(grid.box) != len(cells)
            ):
                self._mesh = (dims,)
                grid = None
        rebind = (
            grid is None
            or grid.coord.shape != coord.shape
            or grid.coord.data_ptr() != coord.data_ptr()
        )
        if not changed and not rebind:
            return self._grid_inputs
        box = self.upload("mesh_box", self._cell.view(-1, 3, 3))
        if rebind:
            mask = torch.ones(len(box), dtype=torch.bool, device=self.device)
            grid = mesh_grid_of_dims(box, coord, self._mesh[0], mask)
            self._grid = grid
            self._grid_inputs = {
                name: empty_pair_graph(coord) if name == ALL_PAIRS else grid
                for name in self._topologies
            }
            self._layout = None
        else:
            grid.box.copy_(box)
            grid.volume.copy_(cell_volume(box))
        return self._grid_inputs

    def frame_parameters(self, value: torch.Tensor, *, default: bool) -> torch.Tensor:
        """Keep a stable replay address across explicit and default frames."""
        if value is not self._default_row:
            self.upload("fparam", value)
            self._default_row = value if default else None
        return self._inputs["fparam"]

    def condition(self, value: np.ndarray) -> torch.Tensor:
        """Keep the last validated frame conditions at a stable device address."""
        if self._condition is None or not np.array_equal(value, self._condition):
            snapshot = value.copy()
            self.upload("charge_spin", torch.from_numpy(snapshot), dtype=torch.float64)
            self._condition = snapshot
        return self._inputs["charge_spin"]

    @property
    def _stable_inputs(self) -> bool:
        """Dynamic all-pairs and explicit reciprocal lists require a direct call."""
        return self._canonical or not self._topologies or self._grid is not None

    def _evaluate(
        self,
        program: GraphProgram,
        graph: CanonicalGraph | NeighborGraph,
        bind: Callable[[CanonicalGraph | NeighborGraph], CanonicalInputs | tuple],
        request: GraphRequest,
    ) -> None:
        inputs = bind(graph)
        if self._engine is not None:
            if self._replayable is None and self._stable_inputs:
                mesh = self._mesh[0] if self._grid is not None else None
                with _CaptureProbe(mesh) as probe:
                    results = invoke_program(program, inputs, request)
                self._replayable = probe.replayable
            else:
                results = invoke_program(program, inputs, request)
        else:
            assert self.types is not None
            results = submit_program(
                program,
                inputs,
                request,
                self.precision,
                bind_tally=self._bind_tally and len(self.types) > 0,
            )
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
                self._host_outputs.pop(key, None)
                continue
            pair = self._host_outputs.get(key)
            if (
                pair is None
                or pair[0].shape != value.shape
                or pair[0].dtype != value.dtype
            ):
                # Capture writes into pinned storage. Keep its NumPy view for
                # the same lifetime and return independent snapshots to callers.
                buf = torch.empty_like(value, device="cpu", pin_memory=True)
                pair = self._host_outputs[key] = (buf, buf.numpy())
            pair[0].copy_(value.detach(), non_blocking=True)

    @staticmethod
    def _edge_extent(live: int, capacity: int) -> int:
        """Keep the padded forward near its live size, even after a small overflow."""
        return min(capacity, live + max(live // 16, 256))

    def run(
        self,
        pairs: GraphSource,
        bind: Callable[[CanonicalGraph | NeighborGraph], CanonicalInputs | tuple],
        edge_dtype: torch.dtype,
        source_csr: bool,
        request: GraphRequest,
    ) -> dict[str, np.ndarray] | dict[str, torch.Tensor]:
        """Run a packed batch and retire an overflowing speculative result."""
        stream = self._bind_stream()
        assert self.types is not None
        nodes = len(self.types)
        frames = pairs.n_local.numel()
        if self._generation != pairs.generation:
            self._stable_steps = 0 if self._generation is not None else 1
            self._generation = pairs.generation
            self._capacity = self._edge_extent(
                pairs.initial_edge_count(), pairs.capacity
            )
        else:
            self._stable_steps += 1
        if self._engine is None and self._native:
            self._engine = graph_session_type()(
                [] if self._types is None else np.unique(self._types).tolist(),
                self._profile,
            )
            self._layout = None

        replayable = self._stable_inputs and (
            not self.device_outputs or self._stable_steps >= 1
        )
        tally = int(native_tally(request.fields))

        def submit(checkpoint: bool) -> None:
            # The engine retires the previous graph before invoking this
            # callback. Retain its inputs until then, even across a resize.
            self._bindings = (
                (pairs, bind)
                if self._engine is not None and torch.cuda.is_current_stream_capturing()
                else None
            )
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
                program = program.recompute_program
            self._evaluate(program, graph, bind, request)

        with GraphSubmission(submit) if self._engine is not None else nullcontext():
            while True:
                if self._engine is None:
                    submit(False)
                else:
                    layout = (
                        pairs.generation,
                        edge_dtype,
                        source_csr,
                        request,
                        self._capacity,
                        nodes,
                        frames,
                    )
                    changed = layout != self._layout
                    if changed:
                        # Drop the last output references before the engine
                        # reclaims the retiring graph's private memory pool.
                        self._outputs.clear()
                        self._host_outputs.clear()
                        self._epoch += 1
                        self._layout = layout
                    # Acquire the host setting before a capture can take the
                    # native capture lock. Replaying a bound graph invokes no
                    # Python program or host BLAS dispatch.
                    with (
                        matmul_scope(self.runner, self.precision)
                        if changed or self._bindings is None
                        else nullcontext()
                    ):
                        self._engine.run(
                            pairs.n_local,
                            nodes,
                            self._capacity,
                            self._epoch,
                            tally,
                            replayable and self._replayable is not False,
                        )
                if not self.device_outputs or self._capacity < pairs.capacity:
                    stream.synchronize()
                if self._capacity >= pairs.capacity:
                    break
                live = int(self._live)
                if live <= self._capacity:
                    break
                self._capacity = self._edge_extent(live, pairs.capacity)
        if self.device_outputs:
            # The replay event covers the launch, not subsequent reads of its
            # output storage. Clones can outlive both the layout and the graph.
            for value in self._outputs.values():
                value.record_stream(stream)
            return {key: value.clone() for key, value in self._outputs.items()}
        return {
            key: self._host_outputs[key][1].copy()
            for key in request.keys
            if key in self._host_outputs
        }
