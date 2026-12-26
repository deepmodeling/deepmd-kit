# SPDX-License-Identifier: LGPL-3.0-or-later
"""PT-expt execution of packed nvalchemi graphs."""

from __future__ import (
    annotations,
)

import logging
from functools import (
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.infer.deep_eval import (
    freeze_single_artifact,
    warn_unfrozen_checkpoint,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.nvalchemi.adapter import (
    GraphBatch,
    Predictions,
)
from deepmd.pt.cxx_op import (
    has_op,
)
from deepmd.pt.utils.nv_nlist import (
    require_nv_available,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)
from deepmd.pt_expt.infer.graph_session import (
    GraphSession,
    graph_inputs,
)
from deepmd.pt_expt.model.model import (
    BaseModel,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
)
from deepmd.pt_expt.utils.matrix_graph import (
    MatrixGraph,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

log = logging.getLogger(__name__)


def _load(
    source: str | torch.nn.Module | dict,
    head: str | int | None,
    device: torch.device | None,
) -> DeepEval:
    if isinstance(source, str) and source.endswith(".dp"):
        from deepmd.dpmodel.utils.serialization import (
            load_dp_model,
        )

        source = load_dp_model(source)["model"]
    if isinstance(source, dict):
        source = BaseModel.deserialize(source)
    model = DeepEval(
        source,
        DeepPot._energy_output_def(),
        auto_batch_size=False,
        head=head,
        device=device,
    )
    kind = model.metadata["lower_input_kind"]
    if kind not in ("graph", CANONICAL_LOWER_KIND):
        raise NotImplementedError(
            f"nvalchemi requires graph or dpa_canonical inputs, got {kind!r}. Use a graph-native checkpoint, ASE or LAMMPS."
        )
    if model.model_type is not DeepPot:
        raise NotImplementedError("nvalchemi requires an energy model.")
    if device is not None and device.type != model._device.type:
        raise ValueError(
            f"The frozen package targets {model._device}, requested {device}. Freeze the model on the target device."
        )
    return model


def _subset(
    batch: GraphBatch, frames: list[int] | range, ptr: np.ndarray
) -> tuple[GraphBatch, torch.Tensor, torch.Tensor]:
    """Renumber whole systems and their matrix entries without compacting edge slots."""
    device = batch.positions.device
    rows = torch.tensor(frames, dtype=torch.int64, device=device)
    sizes = np.diff(ptr)[frames]
    nodes = torch.as_tensor(
        np.concatenate([np.arange(ptr[i], ptr[i + 1], dtype=np.int64) for i in frames]),
        device=device,
    )
    n = batch.positions.shape[0]
    inverse = torch.full((n + 1,), -1, dtype=torch.int32, device=device)
    inverse[nodes] = torch.arange(len(nodes), device=device, dtype=torch.int32)
    indices = batch.matrix.index_select(0, nodes).long()
    matrix = inverse[torch.where(indices >= 0, indices.clamp_max(n), n)]

    def take(t: torch.Tensor | None, index: torch.Tensor) -> torch.Tensor | None:
        return None if t is None else t.index_select(0, index)

    return (
        GraphBatch(
            batch.positions[nodes],
            batch.types[nodes],
            torch.as_tensor(
                np.repeat(np.arange(len(frames), dtype=np.int32), sizes), device=device
            ),
            torch.as_tensor(np.concatenate(([0], sizes.cumsum())), device=device),
            matrix,
            batch.counts[nodes],
            take(batch.shifts, nodes),
            take(batch.cell, rows),
            take(batch.pbc, rows),
            batch.charge_spin[frames] if batch.charge_spin is not None else None,
            take(batch.fparam, rows),
            take(batch.aparam, nodes),
            take(batch.moments, nodes),
            transient_neighbors=True,
        ),
        rows,
        nodes,
    )


class PTExptAdapter:
    """Reuse one inference runner and workspace across packed MD steps."""

    @classmethod
    def supports(cls, model: torch.nn.Module) -> bool:
        return isinstance(model, BaseModel)

    def __init__(
        self,
        model: str | torch.nn.Module,
        *,
        device: torch.device | None,
        head: str | int | None,
        freeze: bool,
    ) -> None:
        # Frozen models retain portable weights for device changes. An eager
        # derivative also needs ordinary parameters that autograd can save.
        snapshot = isinstance(model, BaseModel) and (
            freeze or any(p.is_inference() for p in model.parameters())
        )
        self._source = model.serialize() if snapshot else model
        self._head = head
        self._freeze = freeze
        self._evaluator: DeepEval | None = None
        self._open(device)

    @torch.inference_mode(False)
    def _open(self, device: torch.device | None) -> None:
        model = _load(self._source, self._head, device)
        require_nv_available(model._device, "DeePMDModelWrapper")
        if not has_op("nv_matrix_to_canonical_into", model._device):
            raise RuntimeError(
                f"Operator deepmd::nv_matrix_to_canonical_into is unavailable for {model._device}."
            )
        freezer = model.graph_freezer(self._freeze) if model.eager else None
        if freezer is not None and self._freeze:
            target_device = model._device
            if model.model_path is not None:
                model_path = Path(model.model_path).resolve()
                source: str | torch.nn.Module = str(model_path)
                publish_path: Path | None = model_path.with_name(
                    f"{model_path.stem}-nvalchemi_single.pt2"
                )
                prefix = f".{model_path.stem}-nvalchemi-"
            elif isinstance(self._source, str):
                source_path = Path(self._source).resolve()
                source = model._dpmodel
                publish_path = source_path.with_name(
                    f"{source_path.stem}-nvalchemi_single.pt2"
                )
                prefix = f".{source_path.stem}-nvalchemi-"
            else:
                source = model._dpmodel
                publish_path = None
                prefix = ".dp-nvalchemi-"
            model.close()
            del model
            if publish_path is not None:
                log.info(
                    "Freezing nvalchemi checkpoint %s to %s",
                    self._source,
                    publish_path,
                )
            model = freeze_single_artifact(
                source,
                freezer,
                lambda path: _load(path, None, target_device),
                publish_path=publish_path,
                prefix=prefix,
                report_citations=self._evaluator is None,
            )
        elif freezer is not None and model.model_path is not None:
            warn_unfrozen_checkpoint(
                log, "nvalchemi", "DeePMDModelWrapper(..., freeze=True)"
            )
        self._evaluator = model
        self.device = model._device
        self.cutoff = model.get_rcut()
        self.type_map = model.get_type_map()
        self.dim_fparam = model.get_dim_fparam()
        self.dim_aparam = model.get_dim_aparam()
        self.default_fparam = model.metadata.get("default_fparam")
        self.has_spin = model.get_has_spin()
        fold = model._charge_state_fold
        self.condition_width = (
            fold.width if fold is not None else model.get_dim_chg_spin()
        )
        state = model.metadata.get("default_chg_spin")
        self.charge_default = (
            tuple(float(x) for x in state)
            if self.condition_width and state is not None
            else None
        )
        self._canonical = model.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        if self.device.type == "cuda":
            model._session = GraphSession(
                model.runner, model.metadata, self.device, device_outputs=True
            )
        pair = model._pair_excl
        self._keep = None
        if pair is not None:
            width = len(self.type_map) + 1
            self._keep = torch.as_tensor(
                pair.type_mask, dtype=torch.bool, device=self.device
            ).reshape(width, width)

    @property
    def _model(self) -> DeepEval:
        if self._evaluator is None:
            raise RuntimeError("The nvalchemi adapter is closed.")
        return self._evaluator

    def to(self, device: torch.device) -> None:
        """Rebind compiled packages and table rebuilds on the target device."""
        if device != self.device:
            current = self._model
            self._open(device)
            current.close()

    def close(self) -> None:
        """Release the session, package and any auxiliary table archives."""
        if self._evaluator is not None:
            self._evaluator.close()
            self._evaluator = None
            self._source = None
            self._keep = None

    def _groups(self, batch: GraphBatch) -> list[tuple[list[int] | range, bool]]:
        """Partition only when one forward cannot share a mesh or folded constants."""
        if not batch.frames:
            return [(range(0), False)]
        states = (
            batch.charge_spin if self._model._charge_state_fold is not None else None
        )
        if states is not None and (batch.frames == 1 or np.all(states == states[0])):
            states = None
        periodic = None
        if self._model.metadata.get("topologies") and batch.cell is not None:
            if batch.pbc is None:
                periodic = np.ones(batch.frames, dtype=bool)
            else:
                flags = batch.pbc.detach().cpu().numpy().reshape(-1, 3)
                periodic = flags.all(1)
                if np.any(periodic != flags.any(1)):
                    raise ValueError(
                        "Long-range inference requires fully periodic or non-periodic frames."
                    )
        if states is None and periodic is None:
            return [(range(batch.frames), False)]
        groups = {}
        for i in range(batch.frames):
            key = (
                tuple(states[i]) if states is not None else None,
                periodic is not None and bool(periodic[i]),
            )
            groups.setdefault(key, []).append(i)
        return [(indices, pbc) for (_, pbc), indices in groups.items()]

    def _run(
        self,
        batch: GraphBatch,
        forward: Callable[[GraphBatch, bool], dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Evaluate compatible frames together and restore frame and atom order."""
        groups = self._groups(batch)
        if len(groups) == 1:
            return forward(batch, groups[0][1])
        ptr = batch.ptr.cpu().numpy().astype(np.int64)
        result = {}
        for frames, periodic in groups:
            sub, rows, nodes = _subset(batch, frames, ptr)
            for key, value in forward(sub, periodic).items():
                index, length = (
                    (rows, batch.frames)
                    if key in ("energy", "virial")
                    else (nodes, len(batch.types))
                )
                if key not in result:
                    result[key] = value.new_empty((length, *value.shape[1:]))
                result[key].index_copy_(0, index, value)
        return result

    def _forward(
        self, batch: GraphBatch, periodic: bool, *, stress: bool
    ) -> dict[str, torch.Tensor]:
        if len(batch.types) == 0:
            result = {
                "energy": batch.positions.new_zeros((batch.frames, 1)),
                "force": batch.positions.new_empty((0, 3)),
            }
            if stress:
                result["virial"] = batch.positions.new_zeros((batch.frames, 9))
            if self.has_spin:
                result["force_mag"] = batch.positions.new_empty((0, 3))
                result["mask_mag"] = batch.types.new_empty((0,), dtype=torch.bool)
            return result
        model = self._model
        session = model._session
        source = MatrixGraph(batch, self.cutoff, self._keep, session)
        # The host consumes box data synchronously when it constructs the mesh.
        cells = batch.cell.detach().cpu().numpy().copy() if periodic else None
        state = batch.charge_spin
        if state is not None and model._charge_state_fold is not None:
            state = state[0]
        tail = model.graph_arguments(
            source.types,
            source.count,
            source.positions,
            cells,
            batch.fparam,
            batch.aparam,
            state,
            batch.moments,
            session,
        )
        csr = model._wants_source_csr(False)
        keys = ("energy", "force")
        if stress:
            keys += ("virial",)
        if self.has_spin:
            keys += ("force_mag", "mask_mag")
        if session is not None:
            return session.run(source, tail, model._edge_dtype, csr, False, keys)
        graph = source.compact(
            csr,
            canonical=self._canonical,
            dtype=model._edge_dtype,
            capacity=source.capacity,
        )
        outputs = model.runner(*graph_inputs(graph, source.types), *tail)
        return {key: outputs[key].detach() for key in keys if key in outputs}

    def evaluate(self, batch: GraphBatch, *, stress: bool) -> Predictions:
        """Evaluate the energy and its analytical derivatives in the original order."""
        with torch.inference_mode(False), torch.set_grad_enabled(self._model.eager):
            result = self._run(batch, partial(self._forward, stress=stress))
        return Predictions(
            result["energy"].reshape(-1, 1),
            result["force"].reshape(-1, 3),
            result.get("virial"),
            result.get("force_mag"),
            result.get("mask_mag"),
        )

    @property
    def embedding_dim(self) -> int:
        self._model._require_dpmodel("compute_embeddings")
        return self._model._dpmodel.atomic_model.get_embedding_dim()

    @torch.inference_mode(False)
    @torch.no_grad()
    def embeddings(self, batch: GraphBatch) -> torch.Tensor:
        return self._run(batch, self._embed)["descriptor"]

    def _embed(self, batch: GraphBatch, periodic: bool) -> dict[str, torch.Tensor]:
        model = self._model
        model._check_embedding(batch.charge_spin)
        if not len(batch.types):
            return {"descriptor": batch.positions.new_empty((0, self.embedding_dim))}
        source = MatrixGraph(batch, self.cutoff, self._keep)
        graph = source.compact(
            True, canonical=False, dtype=torch.float64, capacity=source.capacity
        )
        state = model._make_dpmodel_charge_spin_input(batch.frames, batch.charge_spin)
        ret = model._dpmodel.atomic_model.forward_common_embedding_graph(
            graph,
            batch.types,
            fparam=batch.fparam,
            aparam=batch.aparam,
            charge_spin=state,
        )
        return {"descriptor": ret["descriptor"].detach()}
