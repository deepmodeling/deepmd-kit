# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed graph potentials for nvalchemi dynamics."""

from __future__ import (
    annotations,
)

from collections import (
    OrderedDict,
)
from contextlib import (
    ExitStack,
)
from numbers import (
    Integral,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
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

from deepmd.dpmodel.charge_state import (
    validate_charge_state,
    validate_charge_states,
)
from deepmd.dpmodel.elements import (
    PERIODIC_TABLE,
    atomic_number,
)
from deepmd.dpmodel.neighbor.region import (
    cell_volume,
)
from deepmd.execution.runtime.communication import (
    Domain,
)
from deepmd.execution.runtime.device import (
    resolve_device,
)
from deepmd.integrations import (
    check_type_index,
)

from .adapter import (
    GraphAdapter,
)
from .matrix_graph import (
    GraphBatch,
)

if TYPE_CHECKING:
    import os
    from collections.abc import (
        Callable,
        Sequence,
    )

    from nvalchemi._typing import (
        ModelOutputs,
    )
    from nvalchemi.distributed import (
        MLIPSpec,
    )
    from nvalchemi.distributed.config import (
        StrategyKind,
    )
    from nvalchemi.distributed.ops import (
        DistributedContext,
    )

    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.infer import (
        DeepPot,
    )


# Insertion order is the toolkit's result order.
_OUTPUT_FIELDS = {
    "energy": "energy",
    "magnetic_forces": "force_mag",
    "magnetic_mask": "mask_mag",
    "forces": "force",
    "stress": "virial",
}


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


def _parameter_rows(
    value: Sequence[float] | torch.Tensor,
    key: str,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Keep the component axis intact when interpreting packed inputs."""
    tensor = torch.as_tensor(value, dtype=torch.float64, device=device)
    if (
        not width
        or tensor.numel() % width
        or (tensor.ndim > 1 and tensor.shape[-1] != width)
    ):
        raise ValueError(
            f"{key} needs {width} values per entry, got shape {tuple(tensor.shape)}"
        )
    return tensor.reshape(-1, width)


def _type_table(
    names: list[str], mapping: dict[int, int] | None, device: torch.device
) -> torch.Tensor:
    if mapping is None:
        unknown = [n for n in names if n not in PERIODIC_TABLE]
        if unknown:
            raise ValueError(
                f"Supply atomic_number_to_type for non-element types {unknown}."
            )
        mapping = {atomic_number(n): i for i, n in enumerate(names)}
    table = np.full(len(PERIODIC_TABLE) + 1, -1, dtype=np.int64)
    for z, index in mapping.items():
        if (
            not isinstance(z, Integral)
            or isinstance(z, bool)
            or not 1 <= z < len(table)
        ):
            raise ValueError(
                f"Expected an integer atomic number in [1, {len(PERIODIC_TABLE)}], got {z!r}."
            )
        table[z] = check_type_index(index, len(names))
    return torch.as_tensor(table, dtype=torch.int64, device=device)


class DeePMDModelWrapper(nn.Module, BaseModelMixin):
    """Evaluate a potential with full neighborhoods on packed nvalchemi batches.

    On a GPU, update atomic numbers, charges, spin multiplicities, cells and
    periodicity flags with PyTorch operations or replace the tensor after
    an external write. The wrapper reuses input validation while the tensor
    and its version are unchanged. Stress always uses the current volume.

    Parameters
    ----------
    model
        Pass a DeePMD PyTorch model, a PyTorch-backed DeepPot, a registered
        name or a model path. Portable files use PyTorch for packed inputs.
        A PyTorch-backed DeepPot shares its current device, head and
        weights. Its owner manages its lifetime. Use it serially with this
        wrapper, and close it after the wrapper.
    device
        Inference device. Defaults to the configured device.
        Device changes preserve the loaded potential even if the source file
        changes. An existing ``.pt2`` package requires its compiled device type.
    head
        Select a task by name or alias, or use 0 for the first branch.
    freeze
        Export an eligible model for repeated single-domain inference.
        For checkpoints and portable model files, ``freeze=True`` writes
        ``<stem>-nvalchemi_single.pt2`` next to the source and replaces any
        previous independent copy. A symbolic link supplies the output
        directory and stem. The wrapper keeps a private copy until it is closed.
        A live model produces only the private copy. Supported DPA4C
        models are compressed automatically. The default, False, skips
        export and logs a warning for eligible ``.pt`` checkpoints.
    compute_stress
        Include tensile-positive Cauchy stress in the active outputs. Frames
        with periodic axes require a finite, nonzero cell volume for stress.
    neighbor_skin
        Additional candidate distance in ångströms.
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
        model: BaseModel | str | os.PathLike[str] | DeepPot,
        *,
        device: str | torch.device | None = None,
        head: str | Literal[0] | None = None,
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
        with ExitStack() as startup:
            self.adapter = GraphAdapter(
                model,
                device=resolve_device(device) if device is not None else None,
                startup=startup,
                compute_stress=compute_stress,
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
            for name, value, width in (
                ("_default_fparam", default_fparam, self.adapter.dim_fparam),
                ("_default_aparam", default_aparam, self.adapter.dim_aparam),
            ):
                tensor = (
                    None
                    if value is None
                    else _parameter_rows(value, name, width, self.device)
                )
                self.register_buffer(name, tensor, persistent=False)
            self._default_state = None
            if default_charge_spin is not None:
                if not self.adapter.condition_width:
                    raise ValueError("This model has no charge/spin conditioning.")
                self._default_state = tuple(validate_charge_state(default_charge_spin))
            self._clear_metadata()
            outputs = {
                name
                for name, field in _OUTPUT_FIELDS.items()
                if field in self.adapter.available_outputs
            }
            required = {"magnetic_moments"} if self.adapter.has_spin else set()
            active = outputs.copy()
            if not compute_stress:
                active.discard("stress")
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

    def distribution_spec(self, strategy: StrategyKind | None = None) -> MLIPSpec:
        """Use spatial halos and sum per-domain energy and stress once."""
        from nvalchemi.distributed import (
            DistributionSpec,
            MLIPSpec,
            OutputKind,
            OutputSpec,
            Reduce,
        )
        from nvalchemi.distributed.config import (
            StrategyKind,
        )
        from nvalchemi.distributed.ops import (
            HaloStoragePolicy,
        )

        if strategy not in (None, StrategyKind.HALO):
            raise NotImplementedError("DeePMD requires spatial halo partitioning.")
        return MLIPSpec(
            distribution=DistributionSpec(policy=HaloStoragePolicy(), shard_fields=()),
            outputs={
                key: (
                    OutputSpec(OutputKind.PER_GRAPH, Reduce.ALL_REDUCE)
                    if key in ("energy", "stress")
                    else OutputSpec(OutputKind.PER_NODE, Reduce.OWNED_ONLY)
                )
                for key in self.model_config.outputs
            },
        )

    def distributed_setup(self, ctx: DistributedContext) -> None:
        """Bind a halo that covers the host's full search radius."""
        self.adapter.check_domain()
        radius = self.rcut + self.model_config.neighbor_config.skin
        if ctx.halo_config is None or ctx.halo_config.ghost_width < radius:
            raise ValueError(f"DeePMD requires a halo at least {radius} angstrom wide.")
        super().distributed_setup(ctx)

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
        self._stress_cells: tuple[_TensorStamp, bool] | None = None
        self._species: tuple[_TensorStamp, torch.Tensor] | None = None
        self._condition: (
            tuple[_TensorStamp, tuple[float, ...] | None, np.ndarray] | None
        ) = None

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        # The wrapper owns only buffers. Retain their original storage until
        # the target device has accepted both the inputs and the program.
        # Cleanup errors must leave the new session and buffers on the same device.
        with ExitStack() as retire, ExitStack() as rollback:
            rollback.callback(self._buffers.update, self._buffers.copy())
            super()._apply(fn, recurse=recurse)
            if self.device != self.adapter.device:
                self.adapter.to(self.device, retire=retire)
                self._clear_metadata()
            rollback.pop_all()
        return self

    def close(self) -> None:
        """Release graph and device resources."""
        self.adapter.close()
        self._clear_metadata()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _atom_types(self, numbers: torch.Tensor, n: int) -> torch.Tensor:
        if self._species is not None and self._species[0].matches(n, numbers):
            return self._species[1]
        if numbers.dtype not in (torch.int32, torch.int64):
            raise TypeError("atomic_numbers must contain integer atomic numbers")
        z = _prefix(numbers, n).reshape(-1).long()
        mapped = self._lut[z.clamp(0, len(self._lut) - 1)]
        invalid = (z < 1) | (z >= len(self._lut)) | (mapped < 0)
        if invalid.any().item():
            unknown = z[invalid].unique().tolist()
            out_of_range = [v for v in unknown if not 1 <= v < len(self._lut)]
            if out_of_range:
                raise ValueError(
                    f"Atomic numbers must be in [1, {len(PERIODIC_TABLE)}], got {out_of_range}."
                )
            raise ValueError(
                f"No model types for atomic numbers {unknown}. "
                "Specify atomic_number_to_type."
            )
        self._species = _TensorStamp(n, numbers), mapped
        return mapped

    def _charge_spin(self, batch: Batch, n: int) -> np.ndarray | None:
        if not n:
            return None
        charge = getattr(batch, "charge", None)
        spin = getattr(batch, "spin", None)
        if not self.adapter.condition_width:
            if charge is not None or spin is not None:
                raise ValueError("This model has no charge/spin conditioning.")
            return None
        for column in (charge, spin):
            if column is not None and (
                column.dtype == torch.bool or column.is_complex()
            ):
                raise ValueError("Charge and multiplicity must be real integers.")
        default = None
        if charge is None or spin is None:
            default = self._default_state or self.adapter.charge_default
            if default is None:
                raise ValueError(
                    "Both charge and spin are required without a default electronic state."
                )
        if self._condition is not None:
            stamp, previous, states = self._condition
            if default == previous and stamp.matches(n, charge, spin):
                return states
        columns = []
        for column in (charge, spin):
            if column is None:
                continue
            if column.ndim and column.shape[0] == batch.system_capacity:
                column = _prefix(column, n)
            if not column.ndim or column.numel() != n:
                raise ValueError("charge and spin require one value per graph")
            columns.append(column.detach().reshape(n).double())
        if len(columns) == 2:
            states = torch.stack(columns, dim=1).cpu().numpy()
        else:
            states = np.tile(default, (n, 1))
            if columns:
                states[:, int(charge is None)] = columns[0].cpu().numpy()
        validate_charge_states(states)
        self._condition = _TensorStamp(n, charge, spin), default, states
        return states

    def _parameters_for(
        self,
        batch: Batch,
        key: str,
        default: torch.Tensor | None,
        *,
        width: int,
        length: int,
        capacity: int,
    ) -> torch.Tensor | None:
        value = getattr(batch, key, None)
        if value is not None:
            # A vector may contain a flattened batch or a shared row. Only
            # tensors with an entry axis have unused capacity on that axis.
            if (value.ndim > 1 or (value.ndim == 1 and width == 1)) and value.shape[
                0
            ] == capacity:
                value = _prefix(value, length)
            rows = _parameter_rows(value, key, width, self.device)
        elif default is not None:
            rows = default.double()
        elif width:
            raise ValueError(f"{key} is required by this model")
        else:
            return None
        if rows.shape[0] not in (1, length):
            raise ValueError(
                f"{key} needs {width} values per entry for {length} entries"
            )
        return rows.expand(length, width).contiguous()

    def adapt_input(self, data: AtomicData | Batch, **kwargs: Any) -> GraphBatch:
        """Translate the toolkit's MATRIX layout without rebuilding neighbors."""
        return self._pack(data, self.output_data())

    def _pack(self, data: AtomicData | Batch, active: set[str]) -> GraphBatch:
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
        # A periodic frame needs its lattice even when it has no neighbors.
        # Read device flags only to decide whether a missing field is required.
        if cell is None or (matrix.numel() and shifts is None):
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
        fparam = aparam = None
        if active:
            default = self._default_fparam
            if default is None and self.adapter.dim_fparam:
                default = self.adapter.default_fparam
            fparam = self._parameters_for(
                batch,
                self.fparam_key,
                default,
                width=self.adapter.dim_fparam,
                length=nf,
                capacity=batch.system_capacity,
            )
            aparam = self._parameters_for(
                batch,
                self.aparam_key,
                self._default_aparam,
                width=self.adapter.dim_aparam,
                length=n,
                capacity=batch.positions.shape[0],
            )
        domain = None
        if self._dist_ctx is not None:
            from nvalchemi.distributed import (
                current_dd_context,
                refresh_neighbors,
            )

            ctx = current_dd_context()
            if ctx.is_halo and ctx.world_size > 1:
                if nf != 1 or n != ctx.n_padded:
                    raise ValueError(
                        "A spatial domain requires a single owned-plus-halo frame."
                    )
                domain = Domain(ctx.n_owned, ctx.n_atoms_total, refresh_neighbors)
        return GraphBatch(
            domain=domain,
            positions=positions,
            types=self._atom_types(batch.atomic_numbers, n),
            batch_idx=batch_idx,
            ptr=_prefix(batch.batch_ptr, nf + 1),
            matrix=matrix,
            counts=counts,
            shifts=shifts,
            cell=cell,
            pbc=pbc,
            lattice_storage=(batch.cell, getattr(batch, "pbc", None))
            if "stress" in active and nf < batch.system_capacity
            else None,
            charge_spin=self._charge_spin(batch, nf),
            fparam=fparam,
            aparam=aparam,
            moments=moments,
            transient_neighbors=isinstance(data, AtomicData),
            active_outputs=tuple(
                field for name, field in _OUTPUT_FIELDS.items() if name in active
            ),
        )

    def _stress(self, virial: torch.Tensor, data: GraphBatch) -> torch.Tensor:
        """Normalize the symmetric virial with the current three-dimensional volume."""
        # Integrators can evolve a valid cell without a version bump. Reuse
        # only the input checks, never the physical normalization.
        volume = cell_volume(data.cell.double()).reshape(-1)
        checked = self._stress_cells
        cell, pbc = data.lattice_storage or (data.cell, data.pbc)
        if checked is not None and checked[0].matches(data.frames, cell, pbc):
            all_periodic = checked[1]
        else:
            valid = torch.isfinite(volume) & (volume > 0)
            if data.pbc is None:
                accepted, all_periodic = valid.all().item(), True
            else:
                periodic = data.pbc.reshape(-1, 3).any(1).bool()
                accepted, all_periodic = torch.stack(
                    ((valid | ~periodic).all(), periodic.all())
                ).tolist()
            if not accepted:
                raise ValueError(
                    "Stress requires a finite, nonzero cell volume for "
                    "every frame with a periodic axis."
                )
            if volume.is_cuda:
                stamp = _TensorStamp(data.frames, cell, pbc)
                self._stress_cells = stamp, all_periodic
        if not all_periodic:
            periodic = data.pbc.reshape(-1, 3).any(1).bool()
            volume = torch.where(periodic, volume, 1.0)
            virial = torch.where(periodic.view(-1, 1, 1), virial, 0.0)
        return -0.5 * (virial + virial.transpose(-1, -2)) / volume.view(-1, 1, 1)

    @torch.no_grad()
    def adapt_output(
        self, model_output: dict[str, torch.Tensor], data: GraphBatch
    ) -> ModelOutputs:
        """Return energies, forces and symmetric tensile stress in the input dtype."""
        dtype = data.positions.dtype
        result = OrderedDict()
        for name, field in _OUTPUT_FIELDS.items():
            if field not in data.active_outputs:
                continue
            value = model_output[field]
            if field == "mask_mag":
                result[name] = value.reshape(-1).bool()
                continue
            if field == "energy":
                value = value.reshape(data.frames, 1)
            elif field == "virial":
                value = self._stress(value.reshape(-1, 3, 3), data)
            else:
                value = value.reshape(-1, 3)
            result[name] = value.to(dtype)
        return result

    def forward(self, data: AtomicData | Batch, **kwargs: Any) -> ModelOutputs:
        active = self.output_data()
        if not active:
            return OrderedDict()
        batch = self._pack(data, active)
        values = self.adapter.evaluate(batch)
        if batch.domain is not None:
            from nvalchemi.distributed.ops import (
                halo_reverse_exchange,
            )

            # The feature pullback has returned remote gradients. Only
            # endpoint forces on physical images remain to be accumulated.
            ctx = self._dist_ctx
            for key in ("force", "force_mag"):
                if key in values:
                    values[key] = halo_reverse_exchange(
                        values[key], ctx.halo_meta, ctx.halo_config
                    )
        return self.adapt_output(values, batch)

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        width = self.adapter.embedding_dim
        return {"node_embeddings": (width,), "graph_embeddings": (width,)}

    @torch.inference_mode(False)
    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:
        """Write descriptor vectors and their sums over atoms to the batch."""
        batch = self._pack(data, set())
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
