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

from deepmd.execution.exchange import (
    FeatureExchange,
    _Exchange,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.execution.exchange import (
        Partition,
    )

# The native session binds the same two operators to its own partition.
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


def _shape(rows: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(rows, memory_format=torch.contiguous_format)


for _name, _implementation in (("read_rows", _read), ("add_to_owners", _add)):
    if not hasattr(torch.ops.deepmd_domain, _name):
        _library.define(f"{_name}(Tensor rows) -> Tensor")
    _library.impl(_name, _implementation, "CPU")
    _library.impl(_name, _implementation, "CUDA")
    torch.library.register_fake(f"deepmd_domain::{_name}", _shape, lib=_library)


@contextmanager
def transport(partition: Partition, owned: int, total: int) -> Iterator[None]:
    """Bind session-local host callbacks for a synchronous tensor invocation."""
    token = _active.set(FeatureExchange(partition, owned, total))
    try:
        yield
    finally:
        _active.reset(token)


@dataclass(frozen=True, slots=True)
class SamplePartition:
    """One copy of the first owned row for a compiler's trial execution."""

    owned: int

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

    def exchange(self, rows: torch.Tensor) -> torch.Tensor:
        physical = _Exchange.apply(
            rows[: self.total],
            torch.ops.deepmd_domain.read_rows.default,
            torch.ops.deepmd_domain.add_to_owners.default,
        )
        return torch.cat((physical, rows[self.total :]))
