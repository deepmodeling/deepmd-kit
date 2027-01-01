# SPDX-License-Identifier: LGPL-3.0-or-later
"""Layer transfers inside a compiled program for one spatial domain."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.execution.exchange.rows import (
    FeatureExchange,
    SingleDomain,
    _Exchange,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.execution.exchange.rows import (
        Partition,
    )

# The native session binds these operators to its own partition.
# A Python session supplies the transport only for the lifetime of a call.
_active: ContextVar[FeatureExchange] = ContextVar("domain_exchange")
_library = torch.library.Library("deepmd_domain", "FRAGMENT")


def _read(rows: torch.Tensor) -> torch.Tensor:
    return _active.get().exchange(rows)


def _add(rows: torch.Tensor) -> torch.Tensor:
    current = _active.get()
    owned = current.owned
    copies = rows[owned:]
    received = current.route.add_to_owners(copies.contiguous())
    return torch.cat((rows[:owned] + received, torch.zeros_like(copies)))


def _frame_sum(rows: torch.Tensor) -> torch.Tensor:
    return _active.get().route.frame_sum(rows.contiguous())


def _read_sources(rows: torch.Tensor) -> torch.Tensor:
    remote = _active.get().route.remote.read_rows(rows.contiguous())
    return torch.cat((rows, remote))


def _add_sources(rows: torch.Tensor, owned: torch.Tensor) -> torch.Tensor:
    count = owned.shape[0]
    received = _active.get().route.remote.add_to_owners(rows[count:].contiguous())
    return rows[:count] + received


def _source_shape(rows: torch.Tensor) -> torch.Tensor:
    total = torch.library.get_ctx().new_dynamic_size()
    return rows.new_empty((total, rows.shape[1]))


def _owner_shape(rows: torch.Tensor, owned: torch.Tensor) -> torch.Tensor:
    return _shape(owned)


def _shape(rows: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(rows, memory_format=torch.contiguous_format)


for _name, _implementation, _fake in (
    ("read_rows", _read, _shape),
    ("add_to_owners", _add, _shape),
    ("frame_sum", _frame_sum, _shape),
    ("read_sources", _read_sources, _source_shape),
    ("add_sources", _add_sources, _owner_shape),
):
    if not hasattr(torch.ops.deepmd_domain, _name):
        _args = "Tensor rows, Tensor owned" if _name == "add_sources" else "Tensor rows"
        _library.define(f"{_name}({_args}) -> Tensor")
    _library.impl(_name, _implementation, "CPU")
    _library.impl(_name, _implementation, "CUDA")
    torch.library.register_fake(f"deepmd_domain::{_name}", _fake, lib=_library)


@contextmanager
def transport(partition: Partition, owned: int, total: int) -> Iterator[None]:
    """Bind session-local host callbacks for a synchronous tensor invocation."""
    token = _active.set(FeatureExchange(partition, owned, total))
    try:
        yield
    finally:
        _active.reset(token)


@dataclass(frozen=True, slots=True)
class SamplePartition(SingleDomain):
    """One copy of the first owned row for a compiler's trial execution."""

    owned: int

    @property
    def remote(self) -> SamplePartition:
        return self

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        return share.clone()

    def read_rows(self, owned: torch.Tensor) -> torch.Tensor:
        return owned[:1]

    def add_to_owners(self, copies: torch.Tensor) -> torch.Tensor:
        zeros = copies.new_zeros((self.owned - 1, copies.shape[1]))
        return torch.cat((copies, zeros))


@dataclass(frozen=True, slots=True)
class DomainProgram:
    """Expose the read and its transpose without recording addresses or routes."""

    owned: int
    total: int

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        total = torch.ops.deepmd_domain.frame_sum.default
        return _Exchange.apply(share, total, total)

    def sum_sources(
        self,
        owned: torch.Tensor,
        interaction: Callable[[torch.Tensor, torch.Tensor, bool], torch.Tensor],
    ) -> torch.Tensor:
        def transpose(rows: torch.Tensor) -> torch.Tensor:
            return torch.ops.deepmd_domain.add_sources.default(rows, owned)

        sources = _Exchange.apply(
            owned, torch.ops.deepmd_domain.read_sources.default, transpose
        )
        # The source axis has a data-dependent extent. Two zero-charge rows
        # keep matrix strides independent of zero and singleton source counts.
        padded = torch.nn.functional.pad(sources, (0, 0, 0, 2))
        return interaction(owned, padded, True)

    def exchange(self, rows: torch.Tensor) -> torch.Tensor:
        physical = _Exchange.apply(
            rows[: self.total],
            torch.ops.deepmd_domain.read_rows.default,
            torch.ops.deepmd_domain.add_to_owners.default,
        )
        return torch.cat((physical, rows[self.total :]))
