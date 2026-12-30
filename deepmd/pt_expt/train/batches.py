# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device staging and workspace planning for training batches."""

from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from typing import (
    Any,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.dpmodel.batch import (
    normalize_batch,
    split_batch,
)
from deepmd.dpmodel.model.base_model import (
    graph_model,
)
from deepmd.pt_expt.model.batch_graph import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.pt_expt.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)


class Batch(NamedTuple):
    inputs: dict[str, Any]
    labels: dict[str, Any]

    @property
    def frames(self) -> int:
        return self.inputs.get("n_node", self.inputs["atype"]).shape[0]

    def geometry(self, model: torch.nn.Module) -> BatchGraph:
        """Build a detached graph on the model's training layout."""
        model = graph_model(model)
        data = self.inputs
        atype = data["atype"]
        box = data.get("box")
        return build_batch_graph(
            model,
            model.neighbor_graph_method,
            data["coord"].detach().reshape(*atype.shape, 3),
            atype,
            box.reshape(self.frames, 9) if box is not None else None,
            data.get("n_node"),
            spin=data.get("spin") if model.has_spin() else None,
            grid=data.get("grid"),
        )


def to_device(batch: dict[str, Any], *, asynchronous: bool = False) -> Batch:
    """Transfer a normalized batch, preserving integer types and optional inputs."""
    inputs, labels = split_batch(batch)
    for fields in (inputs, labels):
        for key, value in fields.items():
            # Homogeneous availability is known on the host. A partial
            # selection travels with the labels as a Boolean frame vector.
            if isinstance(value, np.bool_):
                fields[key] = bool(value)
                continue
            if not isinstance(value, (np.ndarray, float)):
                continue
            tensor = torch.from_numpy(np.asarray(value))
            dtype = (
                GLOBAL_PT_FLOAT_PRECISION
                if tensor.is_floating_point()
                else tensor.dtype
            )
            if asynchronous:
                tensor = tensor.pin_memory()
            fields[key] = tensor.to(env.DEVICE, dtype=dtype, non_blocking=True)
    return Batch(inputs, labels)


class BatchPrefetch:
    """Stage one deterministic LMDB batch without advancing the sampler.

    The worker issues the graph builder as well as the copies. A builder that
    reads device metadata back to size the graph blocks only that worker.
    """

    def __init__(self, data: LmdbDataSystem, model: torch.nn.Module | None) -> None:
        self.data = data
        self.model = model
        self._stream = torch.cuda.Stream(device=env.DEVICE)
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._pending: (
            tuple[
                Future[dict[str, Any] | None],
                Future[tuple[Batch, BatchGraph | None, torch.cuda.Event] | None],
            ]
            | None
        ) = None
        self._geometry: BatchGraph | None = None
        self._backward_done = torch.cuda.Event()
        self._busy_steps = 0

    @property
    def can_overlap(self) -> bool:
        # A transient backlog (compilation or an unusually dense frame) is
        # insufficient evidence of sustained device work to overlap.
        return self._busy_steps >= 8

    def mark_backward(self) -> None:
        self._backward_done.record(torch.cuda.current_stream(env.DEVICE))

    def observe_overlap(self) -> None:
        # When backward has already finished by the time optimizer work is
        # queued, there is little device work to hide the second thread's
        # Python dispatch. Query the event without waiting for the GPU.
        self._busy_steps = 0 if self._backward_done.query() else self._busy_steps + 1

    def submit(self) -> None:
        """Order reads of immutable graph configuration after initialization."""
        self._stream.wait_stream(torch.cuda.current_stream(env.DEVICE))
        decoded = self._worker.submit(self.data.peek_batch)
        self._pending = decoded, self._worker.submit(self._stage, decoded)

    def _stage(
        self, decoded: Future[dict[str, Any] | None]
    ) -> tuple[Batch, BatchGraph | None, torch.cuda.Event] | None:
        raw = decoded.result()
        if raw is None:
            return None
        try:
            with torch.cuda.device(env.DEVICE), torch.cuda.stream(self._stream):
                batch = to_device(normalize_batch(raw), asynchronous=True)
                graph = batch.geometry(self.model) if self.model is not None else None
                return batch, graph, self._stream.record_event()
        except torch.cuda.OutOfMemoryError:
            # A failed Future retains the traceback and its device tensors.
            # Release the worker frame before the consumer retries the transfer.
            return None

    def take(self) -> Batch | None:
        """Commit the queued read on the main thread and transfer stream ownership."""
        self._geometry = None
        if self._pending is None:
            return None
        (decoded, staged), self._pending = self._pending, None
        raw = decoded.result()
        if raw is None:
            return None
        # Advance the sampler as soon as the logical consumer accepts this
        # batch. Decoding its successor can overlap the current graph build.
        self.data.get_batch()
        result = staged.result()
        if result is None:
            return to_device(normalize_batch(raw))
        batch, graph, event = result
        stream = torch.cuda.current_stream(env.DEVICE)
        stream.wait_event(event)
        tensors = [*batch.inputs.values(), *batch.labels.values()]
        if graph is not None:
            tensors.extend(vars(graph.graph).values())
            tensors.extend((graph.atype, graph.node_index))
            if graph.graph.selection is not None:
                tensors.extend(vars(graph.graph.selection).values())
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                tensor.record_stream(stream)
        self._geometry = graph
        return batch

    def take_geometry(self) -> BatchGraph | None:
        """Transfer the staged geometry to the consumer of the most recent read."""
        graph, self._geometry = self._geometry, None
        return graph

    def close(self) -> None:
        """Finish any outstanding read before the reader is released."""
        self._worker.shutdown()
        self._pending = None


class BatchPlanner:
    """Scale each model's observed peak with its node and edge workload.

    Layer output widths approximate the node workspace. Edge storage includes
    indices, geometry and the per-edge distance and type data of a contact
    clamp. Calibration absorbs the descriptor-specific tape and optimizer
    temporaries. Only tensor shapes and host allocator counters are read.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self._node_bytes = sum(
            p.shape[-1] * p.element_size() for p in model.parameters() if p.ndim >= 2
        )
        self._edge_bytes = 2 * 8 + 3 * GLOBAL_PT_FLOAT_PRECISION.itemsize + 1
        if any(isinstance(m, ContactClamp) for m in model.modules()):
            self._edge_bytes += 3 * 8
        self._scale = 1.0
        self._work = 0
        self._base = 0
        self._budget = 0
        self._peak = 0
        self._profiled_work = 0
        self._steps = 0
        self._sample = False

    def update(self, batch: Batch, geometry: BatchGraph | None) -> None:
        """Sample device headroom to decide whether speculative prefetch is safe."""
        if env.DEVICE.type != "cuda":
            return
        nodes = batch.inputs["atype"].numel()
        edges = 0
        if geometry is not None:
            # Account for both padded outputs and any additional interaction sites.
            nodes = max(nodes, geometry.atype.numel())
            edges = geometry.graph.edge_vec.shape[0]
        self._work = max(1, self._node_bytes * nodes + self._edge_bytes * edges)
        # Sample both sides of optimizer state initialization, then only on
        # significant growth or periodic refresh. Driver queries and allocator
        # traversal need not sit on the critical path of stable batches.
        self._sample = (
            self._steps < 2
            or self._steps % 128 == 0
            or self._work > 1.25 * self._profiled_work
        )
        self._steps += 1
        if self._sample:
            stats = torch.cuda.memory_stats_as_nested_dict(env.DEVICE)
            self._base = stats["allocated_bytes"]["all"]["current"]
            self._peak = stats["allocated_bytes"]["all"]["peak"]
            free, _ = torch.cuda.mem_get_info(env.DEVICE)
            cached = stats["reserved_bytes"]["all"]["current"] - self._base
            self._budget = free + cached
            self._profiled_work = self._work

    def observe(self) -> None:
        """Learn from full batches without resetting the user's peak counters."""
        if not self._sample:
            return
        stats = torch.cuda.memory_stats_as_nested_dict(env.DEVICE)
        peak = stats["allocated_bytes"]["all"]["peak"]
        if peak > self._peak:
            self._scale = max(1.0, (peak - self._base) / self._work)

    @property
    def can_prefetch(self) -> bool:
        """Withhold speculative device allocations near the memory limit."""
        return self._steps > 1 and self._work * self._scale < 0.7 * self._budget
