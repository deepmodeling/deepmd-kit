# SPDX-License-Identifier: LGPL-3.0-or-later
"""Capture DPA4C forward, energy loss and backward for recurring batch shapes."""

from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)

import torch
import torch.distributed as dist

from deepmd.dpmodel.utils.neighbor_graph import (
    compact_nodes,
)
from deepmd.pt_expt.train.graph_gradients import (
    GraphGradients,
    graph_loss,
)
from deepmd.pt_expt.utils.graph_builder import (
    build_neighbor_graph_for_method,
    build_ragged_neighbor_graph,
)

_MAX_GRAPHS = 16


@contextmanager
def training_stream(stream: torch.cuda.Stream | None) -> Iterator[None]:
    """Keep DDP construction, warm-up and eager fallback on the capture stream."""
    if stream is None:
        yield
        return
    current = torch.cuda.current_stream(stream.device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        current.wait_stream(stream)


def _edge_bucket(count: int) -> int:
    """Four bins per octave give at most 25% extra slots."""
    step = 1 << max(0, (count - 1).bit_length() - 3)
    return max(1, (count + step - 1) // step) * step


_FRAME_LABELS = ("energy", "virial")
_NODE_LABELS = ("force", "atom_ener", "atom_pref", "atom_ener_coeff")


def _ragged_labels(labels: dict, nodes: int, frames: int) -> dict:
    """Normalize atom weights that arrive with three flat entries per atom."""
    out = {}
    for name, value in labels.items():
        if value is None:
            continue
        if value.ndim == 0:
            out[name] = value
        elif name in _FRAME_LABELS:
            out[name] = value.reshape(frames, -1)
        elif name in _NODE_LABELS:
            out[name] = value.reshape(nodes, -1)
        elif name == "frame_mask":
            out[name] = value.reshape(frames)
    return out


def graph_stream(trainer: Any) -> torch.cuda.Stream | None:
    """Select a capture stream before DDP constructs its reducer."""
    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or getattr(torch.version, "musa", None) is not None
    ):
        return None
    from deepmd.pt_expt.descriptor.dpa4c import (
        DescrptDPA4C,
    )
    from deepmd.pt_expt.loss import (
        EnergyLoss,
    )
    from deepmd.pt_expt.model.ener_model import (
        EnergyModel,
    )
    from deepmd.pt_expt.model.graph_lower import (
        model_uses_graph_lower,
    )

    model = trainer.model
    if (
        trainer.multi_task
        or trainer.enable_tf32
        or trainer.sharding.enabled
        or (
            trainer.is_distributed
            and "cuda:nccl" not in dist.get_backend_config().split(",")
        )
        or not isinstance(model, EnergyModel)
        or not isinstance(getattr(model.atomic_model, "descriptor", None), DescrptDPA4C)
        or not isinstance(trainer.loss, EnergyLoss)
        or not trainer.loss.supports_ragged_batches
        or trainer.loss.relative_f is not None
        or not model_uses_graph_lower(model)
        or model.has_spin()
        or any(getattr(m, "use_amp", False) for m in model.modules())
        or model.atomic_model.required_topologies()
        or model.get_dim_aparam()
        or model.get_dim_fparam()
        or model.get_dim_chg_spin()
        or model.atomic_output_def()["energy"].r_hessian
        or any(
            p.dtype != torch.float32 or not p.is_cuda
            for p in model.parameters()
            if p.requires_grad
        )
    ):
        return None
    return torch.cuda.Stream(device=next(model.parameters()).device)


class CudaGraphStep:
    """Stage independent batches in shared storage on a single stream.

    Each graph is self-contained. Its gradients are consumed by the optimizer
    before the next replay, and its intermediates may alias any other graph.
    """

    def __init__(self, trainer: Any, stream: torch.cuda.Stream) -> None:
        self.stream = stream
        self.model = trainer.model
        self.mixed = getattr(trainer.training_data, "mixed_systems", False)
        self.wrapper = trainer.wrapper
        self.warmup = 12 if trainer.is_distributed else 3
        self.compiled = trainer.enable_compile
        self.joint = GraphGradients(trainer) if self.compiled else None
        self.graphs: dict = {}
        self.hits = 0
        self.warmed: set = set()
        self.pool = torch.cuda.graphs.graph_pool_handle()
        self.buffers: dict = {}
        self.lr = torch.empty((), device=stream.device, dtype=torch.float64)
        self.schemas: dict = {}
        self.ranks = torch.empty(
            trainer.world_size, 4, dtype=torch.int64, device=stream.device
        )
        # Bound the size of a dense angular edge tensor before committing
        # private-pool memory. Training also needs primal, force and adjoint
        # activations, their workspaces and the original streaming inputs.
        descriptor = self.model.atomic_model.descriptor
        edge_bytes = 4 * descriptor.channels * (descriptor.lmax + 1) ** 2
        free, _ = torch.cuda.mem_get_info(stream.device)
        limit = self.ranks.new_tensor(free // (32 * edge_bytes))
        if trainer.is_distributed:
            dist.all_reduce(limit, op=dist.ReduceOp.MIN)
        self.edge_limit = int(limit)

    def _retire_graphs(self) -> None:
        if self.graphs:
            for capture, *_ in self.graphs.values():
                capture.reset()
            self.graphs.clear()
            self.pool = torch.cuda.graphs.graph_pool_handle()

    def release(self) -> None:
        """Retire the graph pool before freeing any of its input addresses."""
        self._retire_graphs()
        self.buffers.clear()

    def close(self) -> None:
        """Drop the last captured gradients and traces on trainer shutdown."""
        self.wrapper.zero_grad(set_to_none=True)
        self.release()
        self.warmed.clear()
        self.schemas.clear()
        self.joint = None

    def _layout(
        self, atype: torch.Tensor, counts: torch.Tensor, edges: int, schema: tuple
    ) -> tuple:
        """Agree on one ragged bucket, preserving rectangular loss semantics."""
        n, nf = atype.numel(), len(counts)
        local = self.schemas.setdefault(schema, len(self.schemas))
        if len(self.ranks) == 1:
            keys = (local,)
            minimum = n
        else:
            slot = self.ranks.new_tensor([local, n, nf, edges])
            gather = (
                getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
            )
            gather(self.ranks.view(-1), slot)
            self.rank_layouts = self.ranks.tolist()
            keys, sizes, frames, lengths = zip(*self.rank_layouts, strict=True)
            n, minimum, nf, edges = max(sizes), min(sizes), max(frames), max(lengths)
        # Keep tiny batches together. Above 128 nodes use 64-row tiles
        # and grow the tile size geometrically for large systems.
        bits = (n - 1).bit_length()
        tile = 1 << min(bits, max(6, bits - 4))
        nodes = ((n + tile - 1) // tile) * tile
        # Avoid specializing the first force trace to a one-frame tail.
        # A small common tile also keeps rare short batches from compiling
        # another reduction kernel late in an epoch.
        if self.compiled:
            nodes = max(nodes, 32)
            nf = max(nf + int(minimum < nodes), 4)
        else:
            nf += int(minimum < nodes)
        frames = 1 << (nf - 1).bit_length()
        return keys, nodes, frames, _edge_bucket(edges)

    def _stage(self, values: dict, key: tuple) -> dict:
        """Grow a single set of contiguous buffers, retiring stale addresses."""
        _, n, nf, capacity = key
        specs = {}
        grow = False
        templates = values.copy()
        if "label:frame_mask" not in templates:
            templates["label:frame_mask"] = values["counts"].new_empty(
                0, dtype=torch.bool
            )
        for name, value in templates.items():
            shape = list(value.shape)
            axis = int(name == "edge_index")
            if name.startswith("edge_"):
                shape[axis] = capacity
            elif shape:
                shape[0] = n if name == "atype" or name[6:] in _NODE_LABELS else nf
            size = torch.Size(shape).numel()
            specs[name] = shape, size
            buf = self.buffers.get(name)
            if buf is not None and (buf.numel() < size or buf.dtype != value.dtype):
                grow = True
        if self.graphs and len(self.ranks) > 1:
            flag = self.ranks.new_tensor(int(grow))
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            grow = bool(flag.item())
        if grow:
            self._retire_graphs()
        staged = {}
        for name, value in templates.items():
            shape, size = specs[name]
            buf = self.buffers.get(name)
            if buf is None or buf.numel() < size or buf.dtype != value.dtype:
                buf = value.new_empty(1 << (size - 1).bit_length())
                self.buffers[name] = buf
            # Keep the storage address, but expose only the bucket shape to
            # Dynamo. Otherwise equal backing sizes can induce a guard that
            # recompiles during capture after just one buffer has grown.
            staged[name] = buf.narrow(0, 0, size).view(shape).detach()
        return staged

    @staticmethod
    def _copy(staged: dict, values: dict) -> None:
        for name, value in values.items():
            dst = staged[name]
            if value.shape == dst.shape:
                dst.copy_(value)
            else:
                axis = int(name == "edge_index")
                n = value.size(axis)
                dst.narrow(axis, 0, n).copy_(value)
                dst.narrow(axis, n, dst.size(axis) - n).fill_(
                    -1 if name == "atype" else 0
                )
        count = values["atype"].numel()
        frames = len(values["counts"])
        # Isolate any surplus nodes in a frame excluded by the loss.
        if count < staged["atype"].numel():
            staged["counts"][frames].fill_(staged["atype"].numel() - count)
        if "label:frame_mask" not in values:
            mask = staged["label:frame_mask"]
            mask[:frames].fill_(True)
            mask[frames:].zero_()

    def _backward(self, values: dict, signature: tuple) -> tuple:
        if self.joint is not None:
            return self.joint(values, self.lr, signature)
        loss, metrics = graph_loss(self.wrapper, values, self.lr)
        loss.backward()
        return loss.detach(), metrics

    def run(
        self, inputs: dict, labels: dict, rate: float, *, prepare: bool = False
    ) -> tuple | None:
        atype = inputs["atype"]
        method = self.model.neighbor_graph_method
        args = (
            inputs.get("box"),
            self.model.get_rcut(),
            self.model.atomic_model.pair_excl,
        )
        coord = inputs["coord"].reshape(*atype.shape, 3)
        flat = atype.reshape(-1)
        if atype.ndim == 1:
            graph = build_ragged_neighbor_graph(
                method, coord, atype, inputs["n_node"], *args
            )
        else:
            graph = build_neighbor_graph_for_method(method, coord, atype, *args)
        labels = _ragged_labels(labels, len(flat), len(graph.n_node))
        if atype.ndim == 2 and (self.mixed or (flat < 0).any().item()):
            # Compact labels with exactly the same gather used for the nodes.
            graph, index = compact_nodes(graph, flat >= 0)
            flat = flat[index]
            for name in _NODE_LABELS:
                if name in labels and labels[name].ndim:
                    labels[name] = labels[name][index]
        atype, counts = flat, graph.n_node
        schema = (
            atype.dtype,
            graph.edge_vec.dtype,
            tuple(
                (k, v.dtype, v.ndim, v.shape[1:])
                for k, v in labels.items()
                if v is not None
            ),
        )
        key = self._layout(atype, counts, len(graph.edge_mask), schema)
        capacity = key[-1]
        large = capacity > self.edge_limit
        hit = key in self.graphs
        full = not hit and len(self.graphs) >= _MAX_GRAPHS
        if large:
            self.release()
        elif full and self.joint is None:
            return None
        if not prepare:
            self.model.observe_contacts(graph, flat)
        self.lr.fill_(rate)
        values = {
            "atype": atype,
            "counts": counts,
            "edge_index": graph.edge_index,
            "edge_vec": graph.edge_vec,
            "edge_mask": graph.edge_mask,
            **{f"label:{k}": v for k, v in labels.items() if v is not None},
        }
        if large or full:
            # A full cache must keep both the existing input addresses and the
            # warmed joint executor. The ordinary DDP model was never compiled.
            if self.joint is not None and "label:frame_mask" not in values:
                values["label:frame_mask"] = torch.ones_like(counts, dtype=torch.bool)
            if prepare:
                assert self.joint is not None
                return self.joint.local(values, self.lr)
            # A singleton on any rank can select a different local FX trace.
            # All ranks must agree on whether the gradient slots need checking.
            signature = ()
            if self.joint is not None and len(self.ranks) > 1:
                signature = tuple(
                    (s, min(n, 2), min(f, 2), min(e, 2))
                    for s, n, f, e in self.rank_layouts
                )
            with training_stream(self.stream if len(self.ranks) > 1 else None):
                return self._backward(values, signature)
        if hit:
            capture, staged, result, grads = self.graphs[key]
            self._copy(staged, values)
            for param, grad in zip(self.wrapper.parameters(), grads, strict=True):
                param.grad = grad
        else:
            staged = self._stage(values, key)
            self._copy(staged, values)
            if prepare:
                assert self.joint is not None
                return self.joint.local(staged, self.lr)
            # Compiled batches pad both node and frame counts above one.
            signature = (key[0], min(capacity, 2))
            # Trigger lazy specialization outside capture, using a real step.
            if self.warmup or (self.compiled and key not in self.warmed):
                self.warmed.add(key)
                self.warmup = max(self.warmup - 1, 0)
                with training_stream(self.stream):
                    return self._backward(staged, signature)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, pool=self.pool, stream=self.stream):
                result = self._backward(staged, signature)
            self.graphs[key] = (
                capture,
                staged,
                result,
                [p.grad for p in self.wrapper.parameters()],
            )
        capture.replay()
        if hit:
            self.hits += 1
        return result


class CudaGraphPolicy:
    """Adapt CUDA capture to the backend-agnostic trainer policy."""

    def __init__(self, trainer: Any, stream: torch.cuda.Stream) -> None:
        self.trainer = trainer
        self.stream = stream
        self.graph: CudaGraphStep | None = None

    @classmethod
    def create(cls, trainer: Any) -> "CudaGraphPolicy | None":
        """Leave unsupported devices and models on their ordinary path."""
        stream = graph_stream(trainer)
        return cls(trainer, stream) if stream is not None else None

    @property
    def graphs(self) -> dict:
        """Expose capture statistics without owning them in the trainer."""
        return self.graph.graphs if self.graph is not None else {}

    def distribute(self, distribute: Callable[[], None]) -> None:
        """Construct DDP on the stream used by later graph captures."""
        with training_stream(self.stream):
            distribute()

    def finalize(self) -> bool:
        """Create replay state only after DDP and compilation are complete."""
        if self.trainer._element_rows is not None:
            return False
        self.graph = CudaGraphStep(self.trainer, self.stream)
        return True

    def precompile(self, inputs: dict, labels: dict, rate: float) -> None:
        """Warm the rank-local joint graph before the trainer's rendezvous."""
        assert self.graph is not None
        with training_stream(self.stream):
            self.graph.run(inputs, labels, rate, prepare=True)

    def step(
        self,
        inputs: dict,
        labels: dict,
        rate: float,
        eager: Callable[[], tuple],
    ) -> tuple:
        """Replay one batch, retaining stream-ordered eager fallback."""
        assert self.graph is not None
        replay = self.graph.run(inputs, labels, rate)
        if replay is not None:
            return replay
        if not self.trainer.is_distributed:
            return eager()
        with training_stream(self.stream):
            return eager()

    def close(self) -> None:
        """Release captured collectives before the process group shuts down."""
        if self.graph is not None:
            self.graph.close()
            self.graph = None
