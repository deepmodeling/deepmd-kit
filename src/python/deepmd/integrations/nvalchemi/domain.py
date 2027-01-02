# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exchange and validate one physical system on a device mesh."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch
import torch.distributed as dist
from nvalchemi.distributed import (
    current_dd_context,
)
from nvalchemi.distributed.ops import (
    halo_forward_exchange,
    halo_reverse_exchange,
)

from deepmd import (
    execution,
)
from deepmd.atomistic.cell import (
    cell_volume,
    phys2inter,
)
from deepmd.atomistic.charge_state import (
    validate_charge_states,
)

if TYPE_CHECKING:
    from nvalchemi.data import (
        Batch,
    )
    from nvalchemi.distributed.ops import (
        DistributedContext,
        ParticleHaloConfig,
        ParticleHaloMetadata,
    )

    from deepmd.infer.prediction.session import (
        Prepared,
    )

    from .matrix import (
        BatchViews,
    )
    from .model import (
        DeePMDModelWrapper,
    )


def open_box(batch: Batch, margin: float) -> tuple[Batch, torch.Tensor]:
    """Enclose an isolated system in an auxiliary box for spatial partitioning.

    Parameters
    ----------
    batch : Batch
        One nonperiodic system without reserved atom rows.
    margin : float
        Positive distance in Å from the outermost atom to each box face.

    Returns
    -------
    Batch
        Independent input with translated positions and an orthogonal box.
        All axes remain open. Construct the partition from this batch.
    torch.Tensor
        Origin in Å with shape (3,) on the input device. Add it to the
        translated positions to recover the original coordinates.
    """
    if batch.num_graphs != 1 or not len(batch.batch_idx):
        raise ValueError("An open partition box needs one nonempty system.")
    if len(batch.batch_idx) != len(batch.positions):
        raise ValueError("Partition a compact batch without reserved atom rows.")
    if (pbc := getattr(batch, "pbc", None)) is not None and pbc.any():
        raise ValueError("An auxiliary partition box requires three open axes.")
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("The partition margin must be finite and positive.")
    positions = batch.positions
    lower, upper = torch.aminmax(positions, dim=0)
    origin = lower - margin
    local = batch.clone(
        drop=("neighbor_matrix", "num_neighbors", "neighbor_matrix_shifts")
    )
    local.positions = positions - origin
    local.cell = torch.diag(upper - lower + 2 * margin).unsqueeze(0)
    local.pbc = torch.zeros(1, 3, dtype=torch.bool, device=positions.device)
    return local, origin


@dataclass(frozen=True, slots=True)
class _DomainGroup:
    """One submission on the simulation group, including empty domains."""

    group: dist.ProcessGroup
    device: torch.device
    generation: int

    @property
    def rank(self) -> int:
        return self.group.rank()

    @property
    def size(self) -> int:
        return self.group.size()

    def agree(self, local_status: int, /) -> int:
        # DP_INSUFFICIENT_CAPACITY (4) ranks below every fatal status.
        priority = 1 if local_status == 4 else 2 * local_status
        vote = torch.tensor(priority, dtype=torch.int32, device=self.device)
        dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=self.group)
        result = int(vote)
        return 4 if result == 1 else result // 2

    def frame_sum(self, share: torch.Tensor, /) -> torch.Tensor:
        result = share.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(result, group=self.group)
        return result


@dataclass(frozen=True, slots=True)
class RemoteSources(_DomainGroup):
    """Route all remote sources in rank order, independent of the spatial halo."""

    send: list[int]
    receive: list[int]

    @classmethod
    def from_counts(
        cls,
        group: dist.ProcessGroup,
        device: torch.device,
        generation: int,
        counts: list[int],
    ) -> RemoteSources:
        rank = group.rank()
        send = [counts[rank]] * len(counts)
        receive = counts.copy()
        send[rank] = receive[rank] = 0
        return cls(group, device, generation, send, receive)

    def read_rows(self, owned: torch.Tensor, /) -> torch.Tensor:
        rows = owned.new_empty((sum(self.receive), owned.shape[1]))
        # Every other domain reads one copy of the local source block.
        sources = owned.expand(len(self.send) - 1, -1, -1).reshape(-1, owned.shape[1])
        dist.all_to_all_single(
            rows, sources.contiguous(), self.receive, self.send, group=self.group
        )
        return rows

    def add_to_owners(self, contributions: torch.Tensor, /) -> torch.Tensor:
        rows = contributions.new_empty((sum(self.send), contributions.shape[1]))
        dist.all_to_all_single(
            rows, contributions.contiguous(), self.send, self.receive, group=self.group
        )
        return rows.unflatten(0, (len(self.send) - 1, -1)).sum(0)


@dataclass(frozen=True, slots=True)
class _Partition(_DomainGroup):
    """Keep the transport and row correspondence of this evaluation together."""

    meta: ParticleHaloMetadata
    config: ParticleHaloConfig
    counts: list[int]

    @property
    def remote(self) -> RemoteSources:
        return RemoteSources.from_counts(
            self.group, self.device, self.generation, self.counts
        )

    def read_rows(self, owned: torch.Tensor, /) -> torch.Tensor:
        padded = halo_forward_exchange(owned, self.meta, self.config)
        return padded[self.meta.n_owned :]

    def add_to_owners(self, contributions: torch.Tensor, /) -> torch.Tensor:
        # Execution adds each owner's own contribution. The Toolkit primitive
        # expects the complete padded layout, so its local share must be zero.
        zeros = contributions.new_zeros((self.meta.n_owned, contributions.shape[1]))
        return halo_reverse_exchange(
            torch.cat((zeros, contributions)), self.meta, self.config
        )


def agree(group: dist.ProcessGroup, value: object, description: str) -> None:
    peers = [None] * group.size()
    dist.all_gather_object(peers, value, group=group)
    if value is not None and any(peer != value for peer in peers):
        raise ValueError(f"NVALCHEMI domains disagree on {description}.")


def model_signature(model: DeePMDModelWrapper) -> tuple[object, ...]:
    """Compare the physical interpretation of input and output rows across ranks."""
    defaults = model._defaults
    if "aparam" in defaults and len(defaults["aparam"]) != 1:
        raise ValueError(
            "Spatial domains require one shared default_aparam row. "
            "Use aparam_key for atomic values that migrate with their owners."
        )
    config = model.model_config
    return (
        model.session.state_digest(),
        model._lut.tolist(),
        model.magnetic_moments_key,
        model.aparam_key,
        model.fparam_key,
        {key: value.tolist() for key, value in defaults.items()},
        model.rcut,
        config.neighbor_config.skin,
        sorted(config.outputs),
        sorted(config.active_outputs),
    )


def setup(model: DeePMDModelWrapper, ctx: DistributedContext) -> None:
    """Verify a common model and halo coverage before the first exchange."""
    if ctx.world_size <= 1:
        return
    radius = model.rcut + model.model_config.neighbor_config.skin
    signature = None
    try:
        if (
            model.domain is not None
            and model.domain.mesh.get_group() is not ctx.mesh.get_group()
        ):
            raise ValueError("The model was prepared for a different NVALCHEMI mesh.")
        if ctx.n_systems_global != 1:
            raise ValueError("A spatial domain requires one physical system.")
        if ctx.halo_config is None or ctx.halo_config.ghost_width < radius:
            raise ValueError(f"DeePMD requires a halo at least {radius} Å wide.")
        signature = model_signature(model)
    finally:
        agree(ctx.mesh.get_group(), signature, "model, outputs or halo setup")
    ctx.extras["deepmd"] = model


def current(model: DeePMDModelWrapper) -> DistributedContext | None:
    """Resolve routing from the active DistributedModel scope on this call."""
    ctx = current_dd_context()
    if ctx.is_halo and ctx.world_size > 1:
        if ctx.extras.get("deepmd") is not model:
            raise ValueError("DeePMD requires a matching NVALCHEMI domain setup.")
        return ctx
    return None


_CHECKS = (
    "batch_idx or batch_ptr",
    "num_neighbors",
    "neighbor_matrix index",
    "atomic_numbers (check atomic_number_to_type)",
    "positions or model conditions",
    "positions outside the open partition box",
)


def _invalid_rows(batch: BatchViews, owned: int) -> torch.Tensor:
    """Validate the physical inputs and the occupied slots of owned centers."""
    valid = list(batch.row_checks(owned))
    fields = (batch.positions, *batch.conditions.values())
    valid.append(torch.stack([torch.isfinite(field).all() for field in fields]).all())
    # A partitioner can clamp outlying atoms into a domain without sending
    # them to adjacent ranks. A missing pair cannot be recovered from its halo.
    fractional = phys2inter(batch.positions[:owned].double(), batch.cell[0].double())
    covered = ((fractional >= 0) & (fractional <= 1)) | batch.pbc
    valid.append(covered.all())
    return ~torch.stack(valid)


def _frame_fields(
    batch: BatchViews,
    ctx: DistributedContext,
    outputs: list[str],
    dim_fparam: int,
) -> torch.Tensor:
    if batch.frames != 1 or len(batch.types) != ctx.n_padded:
        raise ValueError("Expected a single owned-plus-halo frame.")
    if batch.cell is None or batch.pbc is None:
        raise ValueError("Spatial domains require cell and periodicity flags.")
    header = [
        ctx.n_owned,
        batch.matrix.numel() > 0 and batch.shifts is None,
        batch.positions.element_size(),
        *(key in batch.active_outputs for key in outputs),
    ]
    control = torch.tensor(header, dtype=torch.float64, device="cpu")
    values = [
        batch.counts[: ctx.n_owned].sum().reshape(1),
        control.to(batch.positions.device, non_blocking=True),
        batch.cell.reshape(9),
        batch.pbc.reshape(3),
        batch.charge_spin.reshape(2)
        if batch.charge_spin is not None
        else batch.cell.new_zeros(2),
    ]
    if dim_fparam:
        values.append(
            batch.fparam.reshape(dim_fparam)
            if batch.fparam is not None
            else batch.cell.new_zeros(dim_fparam)
        )
    values.append(_invalid_rows(batch, ctx.n_owned))
    return torch.cat(values)


@torch.inference_mode(False)
@torch.no_grad()
def _partition(
    model: DeePMDModelWrapper, ctx: DistributedContext, data: Batch
) -> tuple[BatchViews, _Partition, bool, Prepared | None]:
    """Agree on the frame before any rank can enter or skip an exchange."""
    spec = model.session.input_specs.get("fparam")
    dim_fparam = 0 if spec is None else spec.axes[-1]
    outputs = sorted(model.model_config.outputs)
    cell_start = 4 + len(outputs)
    pbc_start = cell_start + 9
    charge_start = pbc_start + 3
    width = charge_start + 2 + dim_fparam + len(_CHECKS)
    fields = None
    try:
        batch = model.batch_views(data, collective=True)
        program = None
        if batch.outputs:
            program = model.session.prepare(
                outputs=batch.outputs, target=execution.Target(model.device, "domain")
            )
        fields = _frame_fields(batch, ctx, outputs, dim_fparam)
    finally:
        # A packing error may be local. Publish a negative count before
        # propagating it so peers reject the same attempt without blocking.
        if fields is None:
            fields = torch.full((width,), -1, dtype=torch.float64, device=model.device)
        gathered = fields.new_empty(ctx.world_size * width)
        dist.all_gather_single(gathered, fields, group=ctx.mesh.get_group())

    rows = gathered.reshape(ctx.world_size, width).cpu().numpy()
    rejected = np.flatnonzero(rows[:, 1] < 0)
    if rejected.size:
        raise ValueError(f"NVALCHEMI input rejected on domain rank {rejected[0]}.")
    errors = np.argwhere(rows[:, -len(_CHECKS) :])
    if errors.size:
        rank, field = errors[0]
        raise ValueError(f"Invalid {_CHECKS[field]} on domain rank {rank}.")
    if not np.all(rows[:, 3:] == rows[0, 3:]):
        raise ValueError(
            "NVALCHEMI domains disagree on position dtype, outputs or frame conditions."
        )
    counts = rows[:, 1].astype(int).tolist()
    if sum(counts) != ctx.n_atoms_total:
        raise ValueError("NVALCHEMI ownership does not cover the physical frame.")
    if batch.charge_spin is not None:
        validate_charge_states(rows[:1, charge_start : charge_start + 2])
    pbc = rows[0, pbc_start:charge_start]
    if pbc.any():
        if not pbc.all() and not model.session.supports_partial_pbc:
            raise ValueError("The selected model does not support partial periodicity.")
        if rows[:, 2].any():
            raise ValueError("Periodic domains require neighbor_matrix_shifts.")
    volume = cell_volume(rows[0, cell_start:pbc_start].reshape(3, 3))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("A partition box must have finite, nonzero volume.")
    # The shared metadata read supplies the exact compaction extent, avoiding
    # a separate synchronization to count the occupied matrix entries.
    batch = replace(batch, edge_count=int(rows[ctx.rank, 0]))
    # A fresh halo may change its route even when all owner counts match.
    generation = ctx.extras.get("deepmd_generation", 0) + 1
    ctx.extras["deepmd_generation"] = generation
    partition = _Partition(
        ctx.mesh.get_group(),
        model.device,
        generation,
        ctx.halo_meta,
        ctx.halo_config,
        counts,
    )
    return batch, partition, bool(pbc.any()), program


def evaluate(
    model: DeePMDModelWrapper, ctx: DistributedContext, data: Batch
) -> dict[str, torch.Tensor]:
    """Evaluate the occupied centers, including a rank with no local energy."""
    batch, partition, periodic, program = _partition(model, ctx, data)
    if program is None:
        return {}
    frames, candidates = batch.inputs(
        program.geometry_dtypes(periodic), owned=ctx.n_owned
    )
    result = program(frames, partition=partition, **candidates)
    # Finish the host conversion on every rank before DomainParallel can
    # publish forces. A local rejection must leave every integrator untouched.
    accepted = torch.zeros((), dtype=torch.int32, device=model.device)
    try:
        outputs, checks = model.host_outputs(batch, result)
        accepted = torch.stack(tuple(checks.values())).all().int()
    finally:
        dist.all_reduce(accepted, op=dist.ReduceOp.MIN, group=ctx.mesh.get_group())
    if not accepted.item():
        raise ValueError("NVALCHEMI domain rejected invalid or nonfinite outputs.")
    return outputs
