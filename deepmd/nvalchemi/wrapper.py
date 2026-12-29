# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed graph potentials for nvalchemi dynamics."""

from __future__ import (
    annotations,
)

import os
from collections import (
    OrderedDict,
)
from typing import (
    TYPE_CHECKING,
    Any,
)
from weakref import (
    ref,
)

import numpy as np
import torch
from nvalchemi.data import (
    AtomicData,
    Batch,
)
from nvalchemi.models.base import (
    BaseModelMixin,
    ModelConfig,
    NeighborConfig,
    NeighborListFormat,
)
from torch import (
    nn,
)

from deepmd.backend.backend import (
    Backend,
)
from deepmd.config.charge_state import (
    validate_charge_state,
    validate_charge_states,
)
from deepmd.dpmodel.atomic_model.inner_potential import (
    ELEMENT_TO_Z,
)
from deepmd.pt_expt.checkpoint import (
    CheckpointPath,
)

from .adapter import (
    GraphBatch,
    Predictions,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from nvalchemi._typing import (
        ModelOutputs,
    )
    from typing_extensions import (
        Self,
    )

    from .adapter import (
        NValchemiAdapter,
    )


def _adapter(model: str | nn.Module) -> type[NValchemiAdapter]:
    if isinstance(model, str) and not model.endswith(".dp"):
        backend = Backend.detect_backend_by_model(model)
        return backend().nvalchemi_adapter
    # A .dp container stores portable weights, not an executable backend.
    for backend in dict.fromkeys(
        Backend.get_backends_by_feature(Backend.Feature.NVALCHEMI).values()
    ):
        adapter = backend().nvalchemi_adapter
        if isinstance(model, str) or adapter.supports(model):
            return adapter
    raise NotImplementedError(
        "nvalchemi requires a graph-native PT-expt model. Use dp convert-backend, ASE or LAMMPS."
    )


class _TensorStamp:
    """Track occupied rows by tensor identity, version and shared CPU values."""

    def __init__(self, length: int, *values: torch.Tensor | None) -> None:
        self.length = length
        # An inference tensor has no mutation counter.
        if any(x is not None and x.is_inference() for x in values):
            self.entries = None
            return
        self.entries = []
        for value in values:
            if value is None:
                self.entries.append(None)
                continue
            # NumPy views can mutate CPU storage without changing the tensor
            # version. Keep an independent copy of the occupied rows only.
            snapshot = (
                _prefix(value, length).detach().clone()
                if value.device.type == "cpu"
                else None
            )
            self.entries.append((ref(value), value._version, snapshot))

    def matches(self, length: int, *values: torch.Tensor | None) -> bool:
        if length != self.length or self.entries is None:
            return False
        for item, x in zip(self.entries, values, strict=True):
            if x is None:
                if item is not None:
                    return False
            elif item is None or item[0]() is not x or x._version != item[1]:
                return False
            elif item[2] is not None and not torch.equal(item[2], _prefix(x, length)):
                return False
        return True


def _prefix(value: torch.Tensor, length: int) -> torch.Tensor:
    """Read the occupied rows without creating a view of a full tensor."""
    return value if value.shape[0] == length else value[:length]


def _field(batch: Batch, name: str, length: int) -> torch.Tensor | None:
    value = getattr(batch, name, None)
    return None if value is None else _prefix(value, length)


def _type_table(
    names: list[str], mapping: dict[int, int] | None, device: torch.device
) -> torch.Tensor:
    if mapping is None:
        unknown = [n for n in names if n not in ELEMENT_TO_Z]
        if unknown:
            raise ValueError(
                f"Supply atomic_number_to_type for non-element types {unknown}."
            )
        mapping = {ELEMENT_TO_Z[n]: i for i, n in enumerate(names)}
    table = np.full(119, -1, dtype=np.int64)
    for z, index in mapping.items():
        if not 1 <= z < len(table) or not 0 <= index < len(names):
            raise ValueError(f"Invalid atomic number or type index: {z} -> {index}")
        table[z] = index
    return torch.as_tensor(table, dtype=torch.int64, device=device)


class DeePMDModelWrapper(nn.Module, BaseModelMixin):
    """Evaluate a graph-native potential on packed nvalchemi batches.

    Parameters
    ----------
    model
        An in-memory PT-expt model or a checkpoint path.
    device
        Inference device. The backend selects the default when omitted.
        Device changes preserve the loaded potential even if the source file
        changes. An existing ``.pt2`` package requires its compiled device type.
    head
        Branch of a multi-task checkpoint.
    freeze
        Compile an eligible checkpoint or live model to a single-domain
        ``.pt2`` for repeated inference, by default False. For on-disk
        checkpoints, each call publishes a copy as
        ``<checkpoint-stem>-nvalchemi_single.pt2`` beside the checkpoint while
        retaining a private artifact for the wrapper's lifetime. Supported
        DPA4C models are compressed automatically. When False, direct ``.pt``
        checkpoint inference logs a warning.
    compute_stress
        Include tensile-positive Cauchy stress in the active outputs.
    neighbor_skin
        Additional candidate distance in angstrom.
    atomic_number_to_type
        Mapping from atomic numbers to zero-based model type indices.
    default_charge_spin
        Default total charge and multiplicity.
    default_fparam, default_aparam
        Shared or frame-major and node-major input parameters.
    fparam_key, aparam_key
        Batch fields that override the parameter defaults.
    """

    def __init__(
        self,
        model: nn.Module | str | os.PathLike[str],
        *,
        device: str | torch.device | None = None,
        head: str | int | None = None,
        freeze: bool = False,
        compute_stress: bool = False,
        neighbor_skin: float = 0.0,
        atomic_number_to_type: dict[int, int] | None = None,
        default_charge_spin: Sequence[float] | None = None,
        default_fparam: Sequence[float] | torch.Tensor | None = None,
        default_aparam: Sequence[float] | torch.Tensor | None = None,
        fparam_key: str = "fparam",
        aparam_key: str = "aparam",
    ) -> None:
        super().__init__()
        if not np.isfinite(neighbor_skin) or neighbor_skin < 0:
            raise ValueError("neighbor_skin must be finite and non-negative")
        source = os.fspath(model) if isinstance(model, os.PathLike) else model
        if isinstance(source, str) and source.endswith(".pt"):
            source = CheckpointPath(source)
        self.adapter = _adapter(source)(
            source,
            device=torch.device(device) if device is not None else None,
            head=head,
            freeze=freeze,
        )
        self.rcut = self.adapter.cutoff
        self.register_buffer(
            "_lut",
            _type_table(
                self.adapter.type_map, atomic_number_to_type, self.adapter.device
            ),
            persistent=False,
        )
        self.fparam_key = fparam_key
        self.aparam_key = aparam_key
        if default_fparam is None:
            default_fparam = self.adapter.default_fparam
        for name, value in (("fparam", default_fparam), ("aparam", default_aparam)):
            tensor = (
                None
                if value is None
                else torch.as_tensor(value, device=self.device, dtype=torch.float64)
            )
            self.register_buffer(f"_default_{name}", tensor, persistent=False)
        self._default_state = self.adapter.charge_default
        if default_charge_spin is not None:
            if not self.adapter.condition_width:
                raise ValueError("This model has no charge/spin conditioning.")
            self._default_state = tuple(validate_charge_state(default_charge_spin))
        self._clear_metadata()
        outputs = {"energy", "forces", "stress"}
        required = set()
        if self.adapter.has_spin:
            outputs.update(("magnetic_forces", "magnetic_mask"))
            required.add("magnetic_moments")
        active = outputs.copy()
        if not compute_stress:
            active.remove("stress")
        self.model_config = ModelConfig(
            outputs=frozenset(outputs),
            active_outputs=active,
            autograd_outputs=frozenset(),
            required_inputs=frozenset(required),
            optional_inputs=frozenset(
                {
                    "cell",
                    "pbc",
                    "neighbor_matrix_shifts",
                    "charge",
                    "spin",
                    fparam_key,
                    aparam_key,
                }
            ),
            supports_pbc=True,
            neighbor_config=NeighborConfig(
                cutoff=self.rcut,
                format=NeighborListFormat.MATRIX,
                half_list=False,
                skin=neighbor_skin,
            ),
        )
        self.eval()

    @classmethod
    def from_checkpoint(cls, model_file: str | os.PathLike[str], **kwargs: Any) -> Self:
        """Load a .pt2, .pte, .pt or .dp potential."""
        return cls(model_file, **kwargs)

    @property
    def device(self) -> torch.device:
        """Device on which model inputs reside."""
        return self._lut.device

    def direct_derivative_keys(self) -> set[str]:
        return {"forces", "stress", "magnetic_forces"} & self.model_config.outputs

    def _clear_metadata(self) -> None:
        self._species_stamp: _TensorStamp | None = None
        self._condition_stamp: _TensorStamp | None = None
        self._state: np.ndarray | None = None
        self._types: torch.Tensor | None = None

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        target = fn(self._lut)
        if target.device != self.device:
            self.adapter.to(target.device)
            self._clear_metadata()
        return super()._apply(fn, recurse=recurse)

    def close(self) -> None:
        """Release graph and device resources."""
        self.adapter.close()
        self._clear_metadata()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _atom_types(self, numbers: torch.Tensor, n: int) -> torch.Tensor:
        if self._species_stamp is not None and self._species_stamp.matches(n, numbers):
            return self._types
        if numbers.dtype not in (torch.int32, torch.int64):
            raise TypeError("atomic_numbers must contain integer atomic numbers")
        z = _prefix(numbers, n).reshape(-1).long()
        mapped = self._lut[z.clamp(0, len(self._lut) - 1)]
        invalid = (z < 1) | (z >= len(self._lut)) | (mapped < 0)
        if invalid.any().item():
            raise ValueError(
                f"Unknown atomic numbers {z[invalid].unique().tolist()}. Specify atomic_number_to_type."
            )
        self._types = mapped
        self._species_stamp = _TensorStamp(n, numbers)
        return mapped

    def _charge_spin(self, batch: Batch, n: int) -> np.ndarray | None:
        if not n:
            return None
        charge = getattr(batch, "charge", None)
        spin = getattr(batch, "spin", None)
        if charge is None and spin is None and self._default_state is None:
            return None
        if not self.adapter.condition_width:
            raise ValueError("This model has no charge/spin conditioning.")
        if self._condition_stamp is not None and self._condition_stamp.matches(
            n, charge, spin
        ):
            return self._state
        columns = []
        for column in (charge, spin):
            if column is None:
                if self._default_state is None:
                    raise ValueError(
                        "Both charge and spin are required without a default electronic state."
                    )
                continue
            column = _prefix(column, n)
            if column.numel() != n:
                raise ValueError("charge and spin require one value per graph")
            columns.append(column.detach().reshape(n).double())
        if len(columns) == 2:
            states = torch.stack(columns, dim=1).cpu().numpy()
        else:
            states = np.tile(self._default_state, (n, 1))
            if columns:
                states[:, int(charge is None)] = columns[0].cpu().numpy()
        validate_charge_states(states)
        self._state = states
        self._condition_stamp = _TensorStamp(n, charge, spin)
        return states

    def _parameters_for(
        self, batch: Batch, name: str, length: int
    ) -> torch.Tensor | None:
        key = getattr(self, f"{name}_key")
        value = _field(batch, key, length)
        if value is None:
            value = getattr(self, f"_default_{name}")
        width = getattr(self.adapter, f"dim_{name}")
        if value is None:
            if width:
                raise ValueError(f"{key} is required by this model")
            return None
        t = torch.as_tensor(value, dtype=torch.float64, device=self.device)
        if not width or t.numel() not in (width, length * width):
            raise ValueError(
                f"{key} needs {width} values per entry for {length} entries"
            )
        return t.reshape(-1, width).expand(length, width).contiguous()

    def adapt_input(self, data: AtomicData | Batch, **kwargs: Any) -> GraphBatch:
        """Translate the toolkit's MATRIX layout without rebuilding neighbors."""
        return self._pack(data, frozenset(self.output_data()))

    def _pack(self, data: AtomicData | Batch, active: frozenset[str]) -> GraphBatch:
        batch = Batch.from_data_list([data]) if isinstance(data, AtomicData) else data
        # The graph assignment covers live atoms even when storage has spare rows.
        batch_idx = batch.batch_idx
        n = batch_idx.shape[0]
        nf = batch.num_graphs
        positions = _field(batch, "positions", n)
        if positions.device != self.device:
            raise ValueError(
                f"Batch is on {positions.device}, model is on {self.device}"
            )
        matrix = _field(batch, "neighbor_matrix", n)
        counts = _field(batch, "num_neighbors", n)
        if matrix is None or counts is None:
            raise ValueError(
                "A full MATRIX neighbor list is required. Call nvalchemi.neighbors.compute_neighbors first."
            )
        if matrix.ndim != 2 or matrix.shape[0] != n or counts.numel() != n:
            raise ValueError(
                "Expected neighbor_matrix with shape (N, K) and num_neighbors with shape (N,)"
            )
        cell = _field(batch, "cell", nf)
        pbc = _field(batch, "pbc", nf)
        shifts = _field(batch, "neighbor_matrix_shifts", n)
        # A nonperiodic rebuild can leave an older periodic shift matrix in
        # the batch. Only a matching layout can describe the current images.
        if shifts is not None and shifts.shape != (*matrix.shape, 3):
            shifts = None
        # A cell defaults to full periodicity. Read device flags only when
        # an occupied matrix lacks the information needed to resolve images.
        if matrix.numel() and (cell is None or shifts is None):
            periodic = cell is not None if pbc is None else pbc.any().item()
            if periodic:
                raise ValueError(
                    "Periodic MATRIX neighbor lists require cell and "
                    "neighbor_matrix_shifts matching the current matrix."
                )
        if cell is None and "stress" in active:
            raise ValueError("stress requires a cell")
        moments = None
        if self.adapter.has_spin:
            moments = getattr(batch, "magnetic_moments", None)
            if (
                not isinstance(moments, torch.Tensor)
                or moments.shape != (batch.positions.shape[0], 3)
                or moments.device != self.device
            ):
                raise ValueError(
                    f"magnetic_moments must be a tensor with shape ({batch.positions.shape[0]}, 3) on {self.device}."
                )
            moments = moments[:n]
        return GraphBatch(
            positions,
            self._atom_types(batch.atomic_numbers, n),
            batch_idx,
            _prefix(batch.batch_ptr, nf + 1),
            matrix,
            counts,
            shifts,
            cell,
            pbc,
            self._charge_spin(batch, nf),
            self._parameters_for(batch, "fparam", nf),
            self._parameters_for(batch, "aparam", n),
            moments,
            transient_neighbors=isinstance(data, AtomicData),
            active_outputs=active,
        )

    @torch.no_grad()
    def adapt_output(self, model_output: Predictions, data: GraphBatch) -> ModelOutputs:
        """Return energies, forces and symmetric tensile stress in the input dtype."""
        dtype = data.positions.dtype
        active = data.active_outputs
        result = OrderedDict()
        if "energy" in active:
            result["energy"] = model_output.energy.reshape(data.frames, 1).to(dtype)
        if "magnetic_forces" in active:
            result["magnetic_forces"] = model_output.magnetic_forces.reshape(-1, 3).to(
                dtype
            )
        if "magnetic_mask" in active:
            result["magnetic_mask"] = model_output.magnetic_mask.reshape(-1)
        if "forces" in active:
            result["forces"] = model_output.forces.reshape(-1, 3).to(dtype)
        if "stress" in active:
            w = model_output.virial.reshape(-1, 3, 3)
            a, b, c = data.cell.double().unbind(dim=1)
            volume = (a * torch.linalg.cross(b, c)).sum(-1).abs().view(-1, 1, 1)
            stress = -0.5 * (w + w.transpose(-1, -2)) / volume
            if data.pbc is not None:
                stress = torch.where(
                    data.pbc.reshape(-1, 3).any(1)[:, None, None], stress, 0.0
                )
            result["stress"] = stress.to(dtype)
        return result

    def forward(self, data: AtomicData | Batch, **kwargs: Any) -> ModelOutputs:
        active = frozenset(self.output_data())
        if not active:
            return OrderedDict()
        batch = self._pack(data, active)
        return self.adapt_output(self.adapter.evaluate(batch), batch)

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        width = self.adapter.embedding_dim
        return {"node_embeddings": (width,), "graph_embeddings": (width,)}

    @torch.inference_mode(False)
    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:
        """Write descriptor vectors and their sums over atoms to the batch."""
        batch = self.adapt_input(data, **kwargs)
        nodes = self.adapter.embeddings(batch)
        sums = nodes.new_zeros((batch.frames, nodes.shape[1])).index_add_(
            0, batch.batch_idx.long(), nodes
        )
        if isinstance(data, AtomicData):
            data.node_embeddings = nodes
            data.graph_embeddings = sums
            return data

        # Batch.add_key concatenates live rows, but transport buffers require
        # each field to span the entire capacity of its storage level.
        if "node_embeddings" not in data or "graph_embeddings" not in data:
            schema = data.get_level_schema()
            schema.set("node_embeddings", "atoms", dtype=nodes.dtype)
            schema.set("graph_embeddings", "system", dtype=sums.dtype)
            data.extend_level_schema(schema)
            if data.keys is not None:
                data.keys["node"].add("node_embeddings")
                data.keys["system"].add("graph_embeddings")

        for name, value, capacity in (
            ("node_embeddings", nodes, data.positions.shape[0]),
            ("graph_embeddings", sums, data.system_capacity),
        ):
            if capacity <= len(value):
                data[name] = value
                continue
            target = getattr(data, name, None)
            shape = (capacity, *value.shape[1:])
            if target is None or target.shape != shape or target.dtype != value.dtype:
                data[name] = value.new_empty(shape)
            data[name][: len(value)].copy_(value)
        return data
