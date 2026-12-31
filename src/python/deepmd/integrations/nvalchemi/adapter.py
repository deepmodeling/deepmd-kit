# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate packed nvalchemi graphs with PyTorch."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    ExitStack,
)
from functools import (
    partial,
)
from pathlib import (
    Path,
)
from shutil import (
    copyfile,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

import numpy as np
import torch

from deepmd.dpmodel.serialization import (
    load_dp_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    kernel_target,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    require_nv_available,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    LiveGraph,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)
from deepmd.integrations.single_domain import (
    open_single_model,
)
from deepmd.pretrained import (
    is_portable_model,
    resolve_model_path,
)

from .matrix_graph import (
    GraphBatch,
    MatrixGraph,
)

if TYPE_CHECKING:
    from deepmd.infer.graph.program import (
        GraphRequest,
    )

log = logging.getLogger(__name__)


def _load(
    source: str | BaseModel | dict | DeepPot,
    head: str | Literal[0] | None = None,
    *,
    device: torch.device | None,
) -> DeepPot:
    with ExitStack() as cleanup:
        if isinstance(source, DeepPot):
            potential = source
        else:
            potential = DeepPot(source, auto_batch_size=False, head=head, device=device)
            cleanup.callback(potential.close)
        model = potential.session
        if not isinstance(model, InferenceSession):
            raise ValueError(
                "nvalchemi requires a PyTorch predictor. Pass the portable "
                "model path to load its weights on the requested device."
            )
        if device is not None and device != model.device:
            raise ValueError(
                f"The potential targets {model.device}, requested {device}."
            )
        if model.metadata["bounded_neighbors"]:
            raise NotImplementedError(
                "nvalchemi requires a full neighborhood. "
                "Use ASE or LAMMPS for models with bounded neighborhoods."
            )
        require_nv_available(model.device, "DeePMDModelWrapper")
        if not has_op("nv_matrix_to_canonical_into", model.device):
            raise RuntimeError(
                f"Operator deepmd::nv_matrix_to_canonical_into is unavailable for {model.device}."
            )
        cleanup.pop_all()
        return potential


class _Group:
    """Frame and node maps for one compatible subset of a packed batch."""

    def __init__(
        self,
        frames: list[int],
        periodic: bool,
        offsets: np.ndarray,
        offset: int,
        device: torch.device,
    ) -> None:
        self.frames = frames
        self.periodic = periodic
        self.offset = offset
        sizes = np.diff(offsets)[frames]
        ptr = np.concatenate(([0], sizes.cumsum()))
        # Each selected frame keeps its node order. The same translation
        # maps the global column indices in a row to the group's node axis.
        start = offsets[frames]
        nodes = np.arange(ptr[-1], dtype=np.int64) + np.repeat(start - ptr[:-1], sizes)
        batch_idx = np.repeat(np.arange(len(frames), dtype=np.int32), sizes)
        self.rows = torch.from_numpy(np.asarray(frames, dtype=np.int64)).to(
            device, non_blocking=True
        )
        self.nodes = torch.from_numpy(nodes).to(device, non_blocking=True)
        self.ptr = torch.from_numpy(ptr).to(device, non_blocking=True)
        self.batch_idx = torch.from_numpy(batch_idx).to(device, non_blocking=True)

    def subset(self, batch: GraphBatch, inverse: torch.Tensor) -> GraphBatch:
        """Gather current values without retaining any borrowed matrix data."""
        rows, nodes = self.rows, self.nodes
        indices = batch.matrix.index_select(0, nodes)
        # The last entry is a sentinel for negative and oversized columns.
        # Other groups occupy disjoint intervals in the permuted node axis.
        matrix = inverse[indices.clamp(-1, len(batch.types))] - self.offset

        def take(t: torch.Tensor | None, index: torch.Tensor) -> torch.Tensor | None:
            return None if t is None else t.index_select(0, index)

        return GraphBatch(
            positions=batch.positions.index_select(0, nodes),
            types=batch.types.index_select(0, nodes),
            batch_idx=self.batch_idx,
            ptr=self.ptr,
            matrix=matrix,
            counts=batch.counts.index_select(0, nodes),
            shifts=take(batch.shifts, nodes),
            cell=take(batch.cell, rows),
            pbc=take(batch.pbc, rows),
            charge_spin=(
                batch.charge_spin[self.frames]
                if batch.charge_spin is not None
                else None
            ),
            fparam=take(batch.fparam, rows),
            aparam=take(batch.aparam, nodes),
            moments=take(batch.moments, nodes),
            transient_neighbors=True,
            active_outputs=batch.active_outputs,
        )


class _Partition:
    """One packed permutation, shared by every group with the same membership."""

    def __init__(
        self,
        groups: list[tuple[list[int], bool]],
        ptr: np.ndarray,
        device: torch.device,
    ) -> None:
        self.membership = groups
        self.ptr = ptr.copy()
        self.stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )
        self.groups = []
        offset = 0
        n = int(ptr[-1])
        for frames, pbc in groups:
            group = _Group(frames, pbc, ptr, offset, device)
            # A populated group determines the model output dtypes. An entirely
            # empty batch still uses the adapter's empty-output contract.
            if n and len(group.nodes) == 0:
                continue
            self.groups.append(group)
            offset += len(group.nodes)
        self.skipped_frames = len(self.groups) < len(groups)
        self.inverse = torch.empty(n + 1, device=device, dtype=torch.int32)
        self.inverse[n] = -1
        order = torch.cat([group.nodes for group in self.groups])
        self.inverse[order] = torch.arange(n, device=device, dtype=torch.int32)

    def matches(self, groups: list[tuple[list[int], bool]], ptr: np.ndarray) -> bool:
        return (
            self.membership == groups
            and np.array_equal(self.ptr, ptr)
            and (
                self.stream is None
                or self.stream == torch.cuda.current_stream(self.inverse.device)
            )
        )


class GraphAdapter:
    """Reuse one inference runner and workspace across packed MD steps."""

    _embedding_edge_dtype = torch.float64

    @torch.inference_mode(False)
    def __init__(
        self,
        model: str | BaseModel | DeepPot,
        *,
        startup: ExitStack,
        device: torch.device | None,
        head: str | Literal[0] | None,
        freeze: bool,
        compute_stress: bool,
    ) -> None:
        self._required_outputs = (
            ("energy", "force", "virial") if compute_stress else ("energy", "force")
        )
        self._archive: TemporaryDirectory[str] | None = None
        self._record: dict | None = None
        self._evaluator: InferenceSession | None = None
        self._borrowed = isinstance(model, DeepPot)
        if self._borrowed:
            if head is not None or freeze:
                raise ValueError(
                    "An existing DeepPot retains its selected head and compilation."
                )
            self._bind(_load(model, device=device))
            return
        if not isinstance(model, (str, BaseModel)):
            raise TypeError(
                "Expected a model filename, DeepPot or a DeePMD model, "
                f"got {type(model).__name__}."
            )
        source_path = None
        if isinstance(model, str):
            model = resolve_model_path(model)
        source: str | BaseModel | dict = model
        if isinstance(model, str) and is_portable_model(model):
            source_path = Path(model).resolve()
            source = load_dp_model(model)
        elif isinstance(model, str) and model.endswith((".pte", ".pt2")):
            # Exported programs can move between CPU and CUDA. Compiled
            # packages can only move between CUDA indices. Keep one private
            # inode when a second target exists, including for symlink inputs.
            movable = (
                is_nvidia("cuda") and torch.cuda.is_available()
                if model.endswith(".pte")
                else is_nvidia(backend_device(device)) and torch.cuda.device_count() > 1
            )
            if movable:
                self._archive = TemporaryDirectory(prefix=".dp-nvalchemi-")
                startup.push(self._cleanup_on_failure)
                private = Path(self._archive.name) / Path(model).name
                copyfile(model, private)
                source = str(private)
        self._open(
            source, device, startup, head=head, freeze=freeze, source_path=source_path
        )

    def check_domain(self) -> None:
        """Require a short-range program that accepts the host's transport."""
        model = self._model
        metadata = model.metadata
        if metadata.get("topologies") or metadata.get("canonical_has_long_range"):
            raise NotImplementedError(
                "Long-range models require complete frames in nvalchemi."
            )
        runner = model.graph.runner
        if isinstance(runner, LiveGraph) and runner.route is None:
            return
        if metadata["has_message_passing"]:
            raise NotImplementedError(
                "A deployed multi-hop program requires its native exchange. "
                "Use a live checkpoint without compression for nvalchemi domains."
            )

    def _cleanup_on_failure(
        self, exc_type: object, exc_value: object, traceback: object
    ) -> None:
        if exc_type is not None and self._archive is not None:
            self._archive.cleanup()
            self._archive = None

    def _open(
        self,
        source: str | BaseModel | dict,
        device: torch.device | None,
        startup: ExitStack,
        *,
        head: str | Literal[0] | None = None,
        freeze: bool,
        source_path: Path | None = None,
    ) -> None:
        potential, archive = startup.enter_context(
            open_single_model(
                source,
                partial(_load, device=device),
                head=head,
                freeze=freeze,
                interface="nvalchemi",
                hint="DeePMDModelWrapper(..., freeze=True)",
                logger=log,
                source_path=source_path,
                report_citations=self._evaluator is None,
            )
        )
        self._bind(potential)
        if archive is not None:
            # A package can outlive one device binding. A re-export replaces
            # its private directory only after the target session is ready.
            if self._archive is not None:
                self._archive.cleanup()
            self._archive = archive.directory
            self._record = archive.record

    def _bind(self, potential: DeepPot) -> None:
        model = potential.session
        model.require_outputs(self._required_outputs)
        pair = model.graph.inputs.pair_excl
        keep = (
            torch.as_tensor(pair.table, dtype=torch.bool, device=model.device)
            if pair is not None
            else None
        )
        self._keep = keep
        self.available_outputs = model.available_outputs
        self._partition: _Partition | None = None
        self._evaluator = model
        self.device = model.device
        self.cutoff = model.get_rcut()
        self.type_map = model.get_type_map()
        self.dim_fparam = model.get_dim_fparam()
        self.dim_aparam = model.get_dim_aparam()
        self.has_spin = model.has_spin
        fold = model.charge_state_fold
        self.condition_width = (
            fold.width if fold is not None else model.get_dim_chg_spin()
        )
        state = model.metadata.get("default_chg_spin")
        self.charge_default = (
            tuple(float(x) for x in state)
            if self.condition_width and state is not None
            else None
        )

    @property
    def default_fparam(self) -> torch.Tensor | None:
        """Share the current default row with the prediction session."""
        model = self._model
        model.current_metadata()
        return model.graph.inputs.default_fparam()

    @property
    def _model(self) -> InferenceSession:
        if self._evaluator is None:
            raise RuntimeError("The nvalchemi adapter is closed.")
        return self._evaluator

    @torch.inference_mode(False)
    def to(self, device: torch.device) -> None:
        """Move the selected potential independently of the original filename."""
        if device == self.device:
            return
        if self._borrowed:
            raise ValueError(
                "An existing DeepPot retains its device. Pass a model path "
                "to move the wrapper independently."
            )
        current = self._model
        if (
            isinstance(current.graph.runner, BoxedGraph)
            and device.type != self.device.type
        ):
            if self._record is None:
                raise ValueError(
                    f"The frozen package targets {self.device}, requested {device}. "
                    "Freeze the model on the target device."
                )
            # Compression can specialize the weights for one device type.
            # Re-export from the selected head for the target device.
            with ExitStack() as startup:
                self._open(self._record, device, startup, freeze=True)
        else:
            source = current.eager_record() if current.eager else current.model_path
            with ExitStack() as cleanup:
                candidate = _load(source, device=device)
                cleanup.callback(candidate.close)
                self._bind(candidate)
                cleanup.pop_all()
        current.close()

    def close(self) -> None:
        """Release the session, package and any auxiliary table archives."""
        if self._evaluator is not None:
            if not self._borrowed:
                self._evaluator.close()
            self._evaluator = None
            self._record = None
            if self._archive is not None:
                self._archive.cleanup()
                self._archive = None
            self._keep = None
            self._partition = None

    @staticmethod
    def _long_range_cells(
        batch: GraphBatch,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Read lattice values and possible partition boundaries in one transfer.

        Device integrators can modify the lattice without incrementing the
        tensor version. A periodicity vector is needed only for a mixed batch.
        """
        if not batch.frames or batch.cell is None:
            return None, None, None
        if batch.pbc is None:
            return batch.cell.detach().cpu().numpy(), None, None
        nf = batch.frames
        data = (
            torch.cat(
                (
                    batch.cell.detach().double().reshape(-1),
                    batch.pbc.reshape(-1),
                    batch.ptr,
                )
            )
            .cpu()
            .numpy()
        )
        cells = data[: 9 * nf].reshape(nf, 3, 3)
        flags = data[9 * nf : 12 * nf].reshape(nf, 3)
        periodic = flags.all(1)
        if np.any(periodic != flags.any(1)):
            raise ValueError(
                "Long-range inference requires fully periodic or non-periodic frames."
            )
        if not periodic.any():
            cells = periodic = None
        elif periodic.all():
            periodic = None
        return cells, periodic, data[12 * nf :]

    def _run(
        self,
        batch: GraphBatch,
        *,
        request: GraphRequest | None = None,
        cells: np.ndarray | None = None,
        periodic: np.ndarray | None = None,
        ptr: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run a prediction request or extract descriptors when no request is given.

        Folded charge states require separate passes for both operations.
        Only predictions with long-range interactions supply host cell data.
        """
        model = self._model
        model.current_metadata()
        states = batch.charge_spin if model.charge_state_fold is not None else None
        if states is not None and (batch.frames <= 1 or np.all(states == states[0])):
            states = None

        if states is None and periodic is None:
            return self._forward(batch, cells, request=request)

        if ptr is None:
            ptr = batch.ptr.cpu().numpy()
        ptr = ptr.astype(np.int64, copy=False)
        if ptr[0] or ptr[-1] != len(batch.types) or (np.diff(ptr) < 0).any():
            raise ValueError(
                "Expected nondecreasing frame offsets spanning every atom."
            )
        grouped = {}
        for i in range(batch.frames):
            state = tuple(states[i]) if states is not None else None
            pbc = bool(periodic[i]) if periodic is not None else cells is not None
            grouped.setdefault((state, pbc), []).append(i)
        membership = [(frames, pbc) for (_, pbc), frames in grouped.items()]
        plan = self._partition
        if plan is None or not plan.matches(membership, ptr):
            plan = _Partition(membership, ptr, batch.positions.device)
            self._partition = plan

        groups = plan.groups
        if states is not None:
            # Keep equal electronic states adjacent and start with the tables
            # already bound to the program, including across MD steps.
            current = model.active_charge_state(feature=request is None)
            groups = sorted(
                groups,
                key=lambda group: (
                    tuple(states[group.frames[0]]) != current,
                    tuple(states[group.frames[0]]),
                ),
            )
        frame_keys = request.per_frame_keys if request is not None else frozenset()
        result = {}
        for group in groups:
            sub = group.subset(batch, plan.inverse)
            boxes = cells[group.frames] if group.periodic else None
            for key, value in self._forward(sub, boxes, request=request).items():
                index, length = (
                    (group.rows, batch.frames)
                    if key in frame_keys
                    else (group.nodes, len(batch.types))
                )
                if key not in result:
                    shape = (length, *value.shape[1:])
                    if plan.skipped_frames and key in frame_keys:
                        result[key] = value.new_zeros(shape)
                    else:
                        result[key] = value.new_empty(shape)
                result[key].index_copy_(0, index, value)
        return result

    def _forward(
        self,
        batch: GraphBatch,
        cells: np.ndarray | None,
        *,
        request: GraphRequest | None,
    ) -> dict[str, torch.Tensor]:
        if request is None:
            return self._embed(batch)
        if len(batch.types) == 0 and batch.domain is not None:
            batch = batch.empty_domain()
        if len(batch.types) == 0:
            result = {}
            if "energy" in request.requested:
                result["energy"] = batch.positions.new_zeros((batch.frames, 1))
            if "force" in request.requested:
                result["force"] = batch.positions.new_empty((0, 3))
            if "virial" in request.requested:
                result["virial"] = batch.positions.new_zeros((batch.frames, 9))
            if "force_mag" in request.requested:
                result["force_mag"] = batch.positions.new_empty((0, 3))
            if "mask_mag" in request.requested:
                result["mask_mag"] = batch.types.new_empty((0,), dtype=torch.bool)
            return result
        model = self._model
        replay = model.graph.acquire_replay_session(device_outputs=True)
        source = MatrixGraph(batch, self.cutoff, self._keep, replay)
        state = batch.charge_spin
        if model.charge_state_fold is not None:
            state = model.prepare_charge_spin(
                batch.frames, state[0] if state is not None else None
            )
        outputs = model.graph.evaluate_graph(
            source,
            source.types,
            request,
            batch.fparam,
            batch.aparam,
            batch.moments,
            charge_spin=state,
            positions=source.positions,
            cells=cells,
            domain=batch.domain,
        )
        return {key: outputs[key].detach() for key in request.keys}

    def evaluate(self, batch: GraphBatch) -> dict[str, torch.Tensor]:
        """Evaluate the energy and its analytical derivatives in the original order."""
        request = self._model.graph.request(batch.active_outputs)
        with torch.inference_mode(False), torch.no_grad(), kernel_target(self.device):
            cells = periodic = ptr = None
            if self._model.metadata.get("topologies"):
                cells, periodic, ptr = self._long_range_cells(batch)
            return self._run(
                batch, request=request, cells=cells, periodic=periodic, ptr=ptr
            )

    @property
    def _embedding_spec(self) -> tuple[int, torch.dtype]:
        model = self._model._weights("compute_embeddings")
        return model.atomic_model.get_embedding_spec(torch, self._embedding_edge_dtype)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_spec[0]

    @torch.inference_mode(False)
    @torch.no_grad()
    def embeddings(self, batch: GraphBatch) -> torch.Tensor:
        if batch.domain is not None:
            raise NotImplementedError(
                "Compute embeddings on a complete, unsharded batch."
            )
        with kernel_target(self.device):
            return self._run(batch)["descriptor"]

    def _embed(self, batch: GraphBatch) -> dict[str, torch.Tensor]:
        model = self._model
        charge_spin = model.prepare_embedding(
            batch.frames, batch.charge_spin, output="descriptor"
        )
        if not len(batch.types):
            width, dtype = self._embedding_spec
            return {"descriptor": batch.positions.new_empty((0, width), dtype=dtype)}
        source = MatrixGraph(batch, self.cutoff, self._keep)
        graph = source.compact(
            True,
            canonical=False,
            dtype=self._embedding_edge_dtype,
            capacity=source.capacity,
        )
        ret = model.embedding_graph(
            graph,
            batch.types,
            fparam=batch.fparam,
            aparam=batch.aparam,
            charge_spin=charge_spin,
            output="descriptor",
        )
        return {"descriptor": ret["descriptor"].detach()}
