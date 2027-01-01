# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiate linear transfers within one partitioned physical frame.

The host supplies the transport and fixes its row correspondence and group
until the last backward pass. Every participant, including a domain with
zero rows, must enter the same transfers in the same order. A local energy
share must retain its dependencies on the received tensors even when empty.
"""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Protocol,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )


class Route(Protocol):
    """One fixed mapping between owned and requested rows across domains."""

    def read_rows(self, owned: torch.Tensor, /) -> torch.Tensor:
        """Read rows in request order, allowing repeated rows and relays."""
        ...

    def add_to_owners(self, contributions: torch.Tensor, /) -> torch.Tensor:
        """Sum into fresh owner rows, reversing the order of relay stages."""
        ...


class Group(Protocol):
    """The participating domains of one physical frame."""

    def frame_sum(self, share: torch.Tensor, /) -> torch.Tensor:
        """Sum equally shaped shares and return the whole on each domain."""
        ...


class _Exchange(torch.autograd.Function):
    """Apply a fixed linear map and retain its transpose for differentiation."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        values: torch.Tensor,
        transfer: Callable[[torch.Tensor], torch.Tensor],
        transpose: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        ctx.transfer = transfer
        ctx.transpose = transpose
        return transfer(values)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        # Differentiating the pullback applies the original transfer again.
        return _Exchange.apply(gradient, ctx.transpose, ctx.transfer), None, None


def _exchange_features(
    rows: torch.Tensor,
    transfer: Callable[[torch.Tensor], torch.Tensor],
    transpose: Callable[[torch.Tensor], torch.Tensor],
    accumulation_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Read physical rows once and round only the completed owner's adjoint."""
    dtype = rows.dtype
    if accumulation_dtype is None or accumulation_dtype == dtype:
        return _Exchange.apply(rows, transfer, transpose)

    # The transpose includes the local contribution. Casting the remote
    # partial sum alone would round it before adding the local rows.
    def read(values: torch.Tensor) -> torch.Tensor:
        return transfer(values).to(accumulation_dtype)

    def add(partials: torch.Tensor) -> torch.Tensor:
        return transpose(partials).to(dtype)

    return _Exchange.apply(rows, read, add)


def read_rows(owned: torch.Tensor, route: Route) -> torch.Tensor:
    """Project features with shape (O, D) to the R requested rows.

    O is the local owned count. The result has shape (R, D) and preserves
    the feature dtype and device. Each read contributes to its owner's
    gradient, including separate reads of different periodic images.
    """
    return _Exchange.apply(owned, route.read_rows, route.add_to_owners)


def add_to_owners(contributions: torch.Tensor, route: Route) -> torch.Tensor:
    """Return the owner sums with shape (O, D) of R rows with D components.

    The result contains only the contributions from the requested rows.
    The caller adds any independent local contributions exactly once.
    """
    return _Exchange.apply(contributions, route.add_to_owners, route.read_rows)


def frame_sum(share: torch.Tensor, group: Group) -> torch.Tensor:
    """Replicate the sum of same-shaped shares without changing dtype or device.

    The transpose sums gradients from all consumers. When differentiating
    a replicated final energy, its upstream weights must sum to one.
    """
    return _Exchange.apply(share, group.frame_sum, group.frame_sum)


class Partition(Route, Group, Protocol):
    """Row correspondence and group of a single partitioned frame."""

    remote: Route
    """All other owned rows, required only by open long-range interactions."""


class NativePartition(Partition, Protocol):
    """Transport for a native domain session.

    The host agrees on the group, entry, cell, boundary and effective frame
    conditions before submission. Rank is relative to this group. Advance
    generation whenever ownership or routing changes. Transport operations
    borrow their inputs only for the callback and complete on the current
    stream or order their last use on it. A transport failure is terminal.
    """

    rank: int
    size: int
    generation: int

    def agree(self, local_status: int, /) -> int:
        """Return a shared DP_Status, prioritizing failures over capacity and OK."""
        ...


class SingleDomain:
    """One immutable local route with no peers to consult."""

    __slots__ = ()
    rank = 0
    size = 1
    generation = 0

    def agree(self, local_status: int, /) -> int:
        return local_status


@dataclass(frozen=True, slots=True)
class FeatureExchange:
    """Refresh only atomic copies, leaving appended reference rows private."""

    route: Partition
    owned: int
    total: int

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        return frame_sum(share, self.route)

    def sum_sources(
        self,
        owned: torch.Tensor,
        interaction: Callable[[torch.Tensor, torch.Tensor, bool], torch.Tensor],
    ) -> torch.Tensor:
        """Evaluate blocks of owned targets against all disjoint source rows.

        The first rows of the source axis are the local targets in order.
        Aligned blocks therefore exclude only their diagonal. The final
        target block can be shorter than its matching source block.
        """
        sources = torch.cat((owned, read_rows(owned, self.route.remote)))
        # Keep a single block when its workspace fits. Even an empty target
        # consumes the source exchange so that it enters the transpose.
        width = 512
        if len(owned) * len(sources) <= width**2:
            return interaction(owned, sources, True)

        from functools import (
            partial,
        )

        from torch.utils.checkpoint import (
            checkpoint,
        )

        # Retain the linear source table. Recompute pair intermediates
        # during the pullback without replaying any communication.
        evaluate = interaction
        if torch.is_grad_enabled():
            evaluate = partial(
                checkpoint, interaction, use_reentrant=False, preserve_rng_state=False
            )
        blocks = sources.split(width)
        sums = []
        for i, target in enumerate(owned.split(width)):
            total = evaluate(target, blocks[0], i == 0)
            for j, source in enumerate(blocks[1:], start=1):
                total = total + evaluate(target, source, i == j)
            sums.append(total)
        return torch.cat(sums)

    def read_physical(self, rows: torch.Tensor) -> torch.Tensor:
        """Keep owned rows and fill the remaining physical rows in host order."""
        owners = rows[: self.owned]
        copies = self.route.read_rows(owners)
        if copies.shape != (self.total - self.owned, rows.shape[1]):
            raise ValueError("Expected one feature row per atomic copy")
        return torch.cat((owners, copies, rows[self.total :]))

    def add_physical(self, rows: torch.Tensor) -> torch.Tensor:
        """Add local and remote contributions and clear the copy rows."""
        copies = rows[self.owned : self.total]
        received = self.route.add_to_owners(copies.contiguous())
        owners = rows[: self.owned] + received
        return torch.cat((owners, torch.zeros_like(copies), rows[self.total :]))

    def exchange(
        self, rows: torch.Tensor, /, *, accumulation_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return _exchange_features(
            rows, self.read_physical, self.add_physical, accumulation_dtype
        )


def exchange_rules(outputs: tuple[str, ...]) -> dict[str, str]:
    """Identify additive shares and endpoint contributions of a domain."""
    return {
        name: "frame_sum" if name in ("energy", "virial") else "add_to_owners"
        for name in outputs
        if name != "atom_energy"
    }


@dataclass(frozen=True, slots=True)
class DomainShares:
    """Local tensors before reduction, with owned or full rows per quantity."""

    values: dict[str, torch.Tensor]
    validity: dict[str, torch.Tensor]
    rules: Mapping[str, str]

    @classmethod
    def from_local(
        cls,
        values: dict[str, torch.Tensor],
        validity: dict[str, torch.Tensor],
        owned: int,
    ) -> DomainShares:
        """Take ownership of the local dictionaries and retain only needed rows."""
        rules = exchange_rules(tuple(values))
        # Direct outputs belong to centers. Endpoint contributions retain
        # copies until the reverse transfer reaches the corresponding owners.
        for name in values.keys() - rules.keys():
            values[name] = values[name][:, :owned]
            if name in validity:
                validity[name] = validity[name][:, :owned]
        return cls(values, validity, rules)


def return_outputs(
    shares: DomainShares,
    owned: int,
    partition: Partition,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Return each endpoint contribution once, and replicate each frame sum."""
    result = {}
    validity = {}
    for name, value in shares.values.items():
        operation = shares.rules.get(name)
        if operation == "frame_sum":
            result[name] = frame_sum(value, partition)
            continue
        if operation == "add_to_owners":
            copies = value[0, owned:].flatten(1)
            received = add_to_owners(copies.contiguous(), partition)
            owners = value[:, :owned]
            value = owners + received.reshape(owners.shape)
        result[name] = value
        if (mask := shares.validity.get(name)) is not None:
            validity[name] = mask[:, :owned]
    return result, validity
