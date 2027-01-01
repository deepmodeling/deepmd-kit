# SPDX-License-Identifier: LGPL-3.0-or-later
"""NVALCHEMI spatial sharding, migration and neighbor updates."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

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
)
from nvalchemi.distributed.config import (
    StrategyKind,
)
from nvalchemi.distributed.ops import (
    HaloStoragePolicy,
)
from nvalchemi.distributed.particle_halo import (
    halo_exchange,
)
from nvalchemi.distributed.sharded_batch import (
    HaloShardState,
)
from nvalchemi.distributed.strategy import (
    HaloStrategy,
    _ensure_builtin_strategies,
    register_strategy,
)
from nvalchemi.hooks import (
    NeighborListHook,
)

from .domain import (
    agree,
)

if TYPE_CHECKING:
    from collections.abc import (
        Container,
    )

    from nvalchemi.data import (
        Batch,
    )
    from nvalchemi.distributed import (
        DistributedModel,
        DomainConfig,
    )
    from nvalchemi.distributed.strategy import (
        MigrationPlan,
    )
    from nvalchemi.dynamics import (
        DynamicsStage,
    )
    from nvalchemi.hooks import (
        HookContext,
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
        dist.all_gather_single(rows.view(-1), local, group=group)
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
            agree(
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
        agree(self.process_group, _atom_schema(batch), "atomic fields for migration")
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
        # All ranks exchange before testing for empty adjacency. An ownerless
        # rank can still receive ghosts. Dynamics already supplies this view.
        if state.padded_batch is None:
            halo_exchange(
                state,
                dist_model._halo_config,
                compute_forces=dist_model._needs_forces(),
            )
        batch = state.padded_batch
        if not len(batch.batch_idx) and "neighbor_matrix" not in batch:
            _empty_neighbors(batch)
        return super().run_forward(dist_model, state, wired_fields)


# Toolkit initializes its built-in strategies only while the registry is empty.
_ensure_builtin_strategies()
register_strategy(_FrameHalo, _DomainStrategy)


def _empty_neighbors(batch: Batch) -> None:
    # Toolkit sizes the search workspace by reducing over the center axis.
    # Write its node columns at storage capacity, including for zero frames.
    # Existing buffers retain their width and can accept the next batch.
    capacity = len(batch.positions)
    for key, shape in (
        ("neighbor_matrix", (capacity, 0)),
        ("num_neighbors", (capacity,)),
    ):
        if key not in batch:
            batch._atoms_group[key] = batch.atomic_numbers.new_empty(
                shape, dtype=torch.int32
            )


class DomainNeighbors(NeighborListHook):
    """Construct the occupied part of a spatial neighbor matrix."""

    def __call__(self, ctx: HookContext, stage: DynamicsStage) -> None:
        batch = ctx.batch
        if stage != self.stage or len(batch.batch_idx):
            super().__call__(ctx, stage)
            return
        # Re-entry with the same row count still requires a fresh skin reference.
        self._alloc_N = None
        self._neighbor_matrix = None
        _empty_neighbors(batch)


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
