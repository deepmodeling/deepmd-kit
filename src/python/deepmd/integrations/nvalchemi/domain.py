# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spatial exchange for one physical system distributed over a device mesh."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch
import torch.distributed as dist
from nvalchemi.data import (
    AtomicData,
)
from nvalchemi.distributed import (
    DistributionSpec,
    MLIPSpec,
    OutputKind,
    OutputSpec,
    Reduce,
    current_dd_context,
)
from nvalchemi.distributed.config import (
    StrategyKind,
)
from nvalchemi.distributed.ops import (
    HaloStoragePolicy,
    halo_forward_exchange,
    halo_reverse_exchange,
)
from nvalchemi.distributed.sharded_batch import (
    HaloShardState,
)
from nvalchemi.distributed.strategy import (
    HaloStrategy,
    _ensure_builtin_strategies,
    register_strategy,
)
from nvalchemi.dynamics import (
    DynamicsStage,
)
from nvalchemi.hooks import (
    NeighborListHook,
)

from deepmd import (
    execution,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)
from deepmd.dpmodel.neighbor.region import (
    cell_volume,
    phys2inter,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Container,
    )

    from nvalchemi.data import (
        Batch,
    )
    from nvalchemi.distributed import (
        DistributedModel,
        DomainConfig,
    )
    from nvalchemi.distributed.ops import (
        DistributedContext,
        ParticleHaloConfig,
        ParticleHaloMetadata,
    )
    from nvalchemi.distributed.strategy import (
        MigrationPlan,
    )
    from nvalchemi.hooks import (
        HookContext,
    )

    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.deploy.package import (
        Manifest,
    )
    from deepmd.infer.prediction import (
        Prepared,
    )

    from .matrix import (
        BatchViews,
    )
    from .model import (
        DeePMDModelWrapper,
    )


class _FrameHalo(HaloStoragePolicy):
    """Declare the batch columns carrying replicated and atomic conditions."""

    def __init__(self, model: DeePMDModelWrapper) -> None:
        super().__init__()
        self.levels = model._condition_levels
        # Local, migrated and padded batches are rebuilt through AtomicData.
        # Its custom node properties need not survive Batch.from_data_list.
        self.custom_atoms = tuple(
            key
            for key, level in self.levels
            if level == "atoms" and key not in AtomicData.model_fields
        )

    def check_atomic_inputs(self, fields: Container[str]) -> None:
        for key in self.custom_atoms:
            if key in fields:
                raise ValueError(
                    f"NVALCHEMI domains require a built-in atomic field for {key}. "
                    "Choose an unused node_attrs or node_embeddings column."
                )


def _layout(value: torch.Tensor | None) -> tuple[torch.dtype, torch.Size] | None:
    return None if value is None else (value.dtype, value.shape[1:])


def _atom_schema(batch: Batch) -> tuple[tuple[str, torch.dtype, torch.Size], ...]:
    """Migration sends a separate message for each field in storage order."""
    atoms = batch.level_keys["atoms"]
    return tuple(
        (key, value.dtype, value.shape[1:]) for key, value in batch if key in atoms
    )


class _DomainBatch(HaloShardState):
    """Reconcile the integrator's condition columns before halo exchange."""

    def __init__(self, shard: HaloShardState, inputs: _FrameHalo) -> None:
        super().__init__(
            mesh=shard.mesh,
            atom_fields=shard.fields,
            cell=shard.cell,
            pbc=shard.pbc,
            n_global=shard.n_global,
            partitioner=shard.partitioner,
            system_fields=shard.system_fields,
        )
        self.inputs = inputs

    def _owner_counts(self, batch: Batch) -> list[int]:
        # Carry schema changes with the row counts needed for shard placement.
        # Only a transition requires a full comparison before halo communication.
        levels = batch.level_keys
        misplaced = changed = False
        for key, level in self.inputs.levels:
            value = getattr(batch, key, None)
            if value is not None and key not in levels[level]:
                misplaced = True
            if level == "atoms":
                old = self.fields.get(key)
                changed |= _layout(old) != _layout(value)
        group = self.mesh.get_group()
        local = torch.tensor(
            [len(batch.positions), misplaced, changed], device="cpu", dtype=torch.int64
        ).to(batch.positions.device, non_blocking=True)
        rows = local.new_empty((group.size(), local.numel()))
        dist.all_gather_single(rows, local, group=group)
        counts, invalid, changes = rows.cpu().T.tolist()
        if any(invalid):
            raise ValueError(
                f"Wrong condition level on domain rank {invalid.index(1)}."
            )
        if any(changes):
            # A custom key may already have disappeared when constructing
            # the initial local batch from the scattered tensors.
            custom = tuple(
                key
                for key in self.inputs.custom_atoms
                if key in batch or key in self.fields
            )
            _agree(
                group, (_atom_schema(batch), custom), "atomic fields for halo exchange"
            )
            self.inputs.check_atomic_inputs(custom)
        return counts

    def update_from_batch(self, batch: Batch) -> None:
        """Replace the stored rows and remove omitted inputs from both views."""
        counts = self._owner_counts(batch)
        self.cell = batch.cell.detach().clone()
        self.partitioner.update_cell(self.cell)
        for key, level in self.inputs.levels:
            if key not in batch:
                # A same-size halo is refreshed in place. Toolkit overwrites
                # supplied columns but retains prior values for absent ones.
                self.system_fields.pop(key, None)
                self.policies.pop(key, None)
                self.fields.pop(key, None)
                if self.padded_batch is not None and key in self.padded_batch:
                    del self.padded_batch[key]
            elif level == "system":
                self.system_fields[key] = batch[key]
            else:
                self.policies[key] = self.policies["positions"]
        for key, policy in self.policies.items():
            if key not in batch:
                continue
            rows = batch[key]
            if key not in self.fields or self.fields[key].to_local() is not rows:
                self.fields[key] = policy.place_from_local(
                    rows, mesh=self.mesh, sizes=counts
                )


class _DomainStrategy(HaloStrategy):
    """Validate each exchange against the current integrator batch."""

    def scatter(
        self, global_batch: Batch | None, mesh: Any, config: DomainConfig, src: int = 0
    ) -> _DomainBatch:
        shard = super().scatter(global_batch, mesh, config, src)
        return _DomainBatch(shard, self.policy)

    def apply_migration(
        self, state: _DomainBatch, batch: Batch, plan: MigrationPlan
    ) -> Batch:
        # A deferred migration precedes even the first hook of the next
        # step. Different node columns would desynchronize its all-to-alls.
        if not plan.is_pending:
            return batch
        plan.work.wait()
        decision = plan.flag.cpu()
        if not decision.item():
            return batch
        _agree(self.process_group, _atom_schema(batch), "atomic fields for migration")
        self.policy.check_atomic_inputs(batch.level_keys["atoms"])
        return super().apply_migration(state, batch, replace(plan, flag=decision))

    def run_forward(
        self,
        dist_model: DistributedModel,
        state: HaloShardState,
        wired_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # DistributedModel accepts a freshly scattered shard directly.
        self.policy.check_atomic_inputs(state.fields)
        return super().run_forward(dist_model, state, wired_fields)


# Toolkit initializes its built-in strategies only while the registry is empty.
_ensure_builtin_strategies()
register_strategy(_FrameHalo, _DomainStrategy)


class DomainNeighbors(NeighborListHook):
    """Construct the occupied part of a spatial neighbor matrix."""

    def _runs_on_stage(self, stage: DynamicsStage) -> bool:
        return stage == DynamicsStage.BEFORE_COMPUTE

    def __call__(self, ctx: HookContext, stage: DynamicsStage) -> None:
        batch = ctx.batch
        if len(batch.batch_idx):
            super().__call__(ctx, stage)
            return
        # A search over zero centers has an empty adjacency. Toolkit search
        # hooks size their workspace by reducing over the center axis.
        for key, shape in (("neighbor_matrix", (0, 0)), ("num_neighbors", (0,))):
            rows = batch.atomic_numbers.new_empty(shape)
            batch.add_key(key, [rows], level="node", overwrite=True)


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
class _Remote:
    """Route all remote sources in rank order, independent of the spatial halo."""

    group: dist.ProcessGroup
    send: list[int]
    receive: list[int]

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
class _Partition:
    """Keep the transport and row correspondence of this evaluation together."""

    meta: ParticleHaloMetadata
    config: ParticleHaloConfig
    counts: list[int]

    @property
    def remote(self) -> _Remote:
        rank = self.config.rank
        send = [self.meta.n_owned] * len(self.counts)
        receive = self.counts.copy()
        send[rank] = receive[rank] = 0
        return _Remote(self.config.mesh.get_group(), send, receive)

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

    def frame_sum(self, share: torch.Tensor, /) -> torch.Tensor:
        result = share.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(result, group=self.config.mesh.get_group())
        return result


def distribution_spec(
    model: DeePMDModelWrapper, strategy: StrategyKind | None
) -> MLIPSpec:
    """Declare the frame totals and owner rows returned by the domain evaluator."""
    if strategy not in (None, StrategyKind.HALO):
        raise NotImplementedError("DeePMD requires spatial halo partitioning.")
    return MLIPSpec(
        distribution=DistributionSpec(policy=_FrameHalo(model), shard_fields=()),
        outputs={
            key: (
                OutputSpec(OutputKind.PER_GRAPH)
                if key in ("energy", "stress")
                else OutputSpec(OutputKind.PER_NODE, Reduce.OWNED_ONLY)
            )
            for key in model.model_config.outputs
        },
    )


def _signature(model: DeePMDModelWrapper) -> tuple[object, ...]:
    """Compare the physical interpretation of input and output rows across ranks."""
    config = model.model_config
    return (
        model.session.state_digest(),
        model._lut.tolist(),
        model.magnetic_moments_key,
        model.aparam_key,
        model.fparam_key,
        {key: value.tolist() for key, value in model._defaults.items()},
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
        signature = _signature(model)
    finally:
        _agree(ctx.mesh.get_group(), signature, "model, outputs or halo setup")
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
    partition = _Partition(ctx.halo_meta, ctx.halo_config, counts)
    return batch, partition, bool(pbc.any()), program


def evaluate(
    model: DeePMDModelWrapper, ctx: DistributedContext, data: Batch
) -> dict[str, torch.Tensor]:
    """Evaluate the occupied centers, including a rank with no local energy."""
    batch, partition, periodic, program = _partition(model, ctx, data)
    if program is None:
        return {}
    frames, candidates = batch.inputs(
        model.session.precision, periodic=periodic, owned=ctx.n_owned
    )
    result = program(frames, partition=partition, **candidates)
    # Finish the host conversion on every rank before DomainParallel can
    # publish forces. A local rejection must leave every integrator untouched.
    accepted = torch.zeros((), dtype=torch.int32, device=model.device)
    try:
        outputs, checks = model.host_outputs(batch, result)
        valid = list(checks.values())
        valid.extend(torch.isfinite(value).all() for value in outputs.values())
        accepted = torch.stack(valid).all().int()
    finally:
        dist.all_reduce(accepted, op=dist.ReduceOp.MIN, group=ctx.mesh.get_group())
    if not accepted.item():
        raise ValueError("NVALCHEMI domain rejected invalid or nonfinite outputs.")
    return outputs


def _broadcast[T](group: dist.ProcessGroup, value: T) -> T:
    message = [value]
    dist.broadcast_object_list(message, group_src=0, group=group)
    return message[0]


def _agree(group: dist.ProcessGroup, value: object, description: str) -> None:
    peers = [None] * group.size()
    dist.all_gather_object(peers, value, group=group)
    if value is not None and any(peer != value for peer in peers):
        raise ValueError(f"NVALCHEMI domains disagree on {description}.")


def _accept(
    model: DeePMDModelWrapper,
    stage: tuple[Path, str],
    accept: Callable[[Artifact], None],
) -> Manifest:
    """Load one pinned generation on every rank before the publisher returns."""
    from tempfile import (
        TemporaryDirectory,
    )

    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.deploy.package import (
        inspect,
    )

    group = model.domain.mesh.get_group()
    path, identity = stage
    # Staging directories need not be shared between nodes. Send the file
    # only when some member cannot open the writer's temporary path.
    visible = [None] * group.size()
    dist.all_gather_object(visible, path.is_file(), group=group)
    accepted = None
    try:
        with ExitStack() as local:
            if not all(visible):
                payload = None
                try:
                    if group.rank() == 0:
                        payload = path.read_bytes()
                finally:
                    payload = _broadcast(group, payload)
                if payload is None:
                    raise ValueError("The writer could not read the staged program.")
                if not visible[group.rank()]:
                    directory = local.enter_context(TemporaryDirectory())
                    path = Path(directory) / "model.pt2"
                    path.write_bytes(payload)
            info = inspect(path)
            if info.identity != identity:
                raise ValueError("NVALCHEMI domains received different programs.")
            # The session pins the file for all subsequent reads.
            accept(Artifact(path, info))
        accepted = _signature(model)
    finally:
        _agree(group, accepted, "model, outputs or acceptance of the staged program")
    return info


def freeze_domain(
    model: DeePMDModelWrapper,
    source: str | Path | torch.nn.Module,
    destination: str | Path | None,
    *,
    task: str | None,
    device: str | torch.device | None,
    accept: Callable[[Artifact], None],
    dynamic_charge_spin: bool,
) -> Artifact:
    """Publish from the mesh leader after every rank accepts the same program."""
    from deepmd import (
        deploy,
        infer,
    )
    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.device import (
        resolve_device,
    )
    from deepmd.integrations.freeze import (
        select_potential,
    )

    config = model.domain
    group = config.mesh.get_group()
    signature = None
    try:
        selected, path, outputs = select_potential(
            source, destination, task=task, host="nvalchemi", scope="domain"
        )
        target = execution.Target(resolve_device(device), "domain")
        with infer.open_session(selected.model, device=target.device) as session:
            signature = (
                session.state_digest(),
                selected.task,
                outputs,
                path.absolute(),
                target.device.type,
                config.grid_dims,
                config.effective_ghost_width(),
                dynamic_charge_spin,
            )
    finally:
        _agree(group, signature, "model, task, destination or execution target")

    def inspect_stage(staged: Artifact) -> None:
        stage = _broadcast(group, (staged.path.absolute(), staged.identity))
        _accept(model, stage, accept)

    # The leader sends a stage, then a publication decision. A failure before
    # the callback sends only the failure decision, releasing waiting readers.
    final = None
    if group.rank() == 0:
        try:
            artifact = deploy.freeze(
                selected,
                path,
                entries=((execution.Request(outputs=outputs), target),),
                compression="auto",
                dynamic_charge_spin=dynamic_charge_spin,
                accept=inspect_stage,
            )
            final = artifact.path
        finally:
            _broadcast(group, final)
        return artifact

    stage = _broadcast(group, None)
    if stage is None:
        raise RuntimeError("NVALCHEMI program generation failed on the writer.")
    try:
        info = _accept(model, stage, accept)
    finally:
        final = _broadcast(group, None)
    if final is None:
        raise RuntimeError("NVALCHEMI program publication failed on the writer.")
    return Artifact(final, info)
