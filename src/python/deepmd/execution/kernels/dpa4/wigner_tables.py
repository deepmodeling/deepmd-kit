# SPDX-License-Identifier: LGPL-3.0-or-later
"""Polynomial tables for dense and packed Wigner rotations."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch
from torch._subclasses.fake_tensor import (
    FakeTensor,
)

from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    build_m_major_index,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    generate_monomials,
    lift_monomial_coefficients,
    wigner_monomial_coefficients,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )


def _concrete(tables: tuple[torch.Tensor, ...]) -> bool:
    return not any(isinstance(t, FakeTensor) for t in tables)


class WignerTables:
    """Immutable polynomial tables on the host and the most recent compute device.

    A fake tensor belongs to a single tracing context. Only concrete copies
    can be reused across forward passes and traces.
    """

    def __init__(self, *tables: torch.Tensor) -> None:
        # The same constants serve inference and a later force pullback.
        with torch.inference_mode(False), torch.no_grad():
            self.host = tuple(t.clone() if t.is_inference() else t for t in tables)
        self.cacheable = _concrete(self.host)
        self._device_tables = self.host

    def on(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Materialize the operands together on the requested device."""
        tables = self._device_tables
        if tables[0].device != device:
            with torch.inference_mode(False), torch.no_grad():
                tables = tuple(table.to(device) for table in self.host)
            if _concrete(tables):
                self._device_tables = tables
        return tables


_RUN_TABLE_CACHE: dict[int, tuple[WignerTables, WignerTables]] = {}


def wigner_entries(lmax: int, mmax: int = 1) -> Iterator[tuple[int, int, int]]:
    """Yield reduced row, dense row and dense column in packed Wigner order."""
    # A scalar block has only its m=0 row in the packed three-band layout.
    if lmax == 0 and mmax == 1:
        mmax = 0
    rows = build_m_major_index(lmax, mmax)
    for reduced, row in enumerate(rows.tolist()):
        degree = math.isqrt(row)
        for column in range(degree**2, (degree + 1) ** 2):
            yield reduced, row, column


def cached_wigner_runs(
    edge_cache: EdgeCache,
    lmax: int,
    build: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Share differentiable packed rows of one degree within the same geometry."""
    store = getattr(edge_cache, "wigner_runs", None)
    if store is None:
        return build(edge_cache.edge_quat)
    if lmax not in store:
        store[lmax] = build(edge_cache.edge_quat)
    return store[lmax]


def _run_coefficients(lmax: int) -> np.ndarray:
    """Select the structural entries before raising the polynomial degree."""
    entries = list(wigner_entries(lmax))
    coeff = np.zeros((len(entries), 1), dtype=np.float64)
    for degree in range(lmax + 1):
        if degree:
            coeff = lift_monomial_coefficients(coeff, degree - 1)
        block = wigner_monomial_coefficients(degree)
        start = degree**2
        width = 2 * degree + 1
        for slot, (_, row, column) in enumerate(entries):
            if start <= row < start + width:
                coeff[slot] = block[(row - start) * width + column - start]
    return coeff


def wigner_run_tables(lmax: int, *, derivative: bool = False) -> WignerTables:
    """
    Polynomial tables that map a unit quaternion onto the packed Wigner run.

    Every entry of the packed block-diagonal run of degree ``l`` is a
    homogeneous polynomial of degree ``2 l`` in the quaternion; multiplying by
    powers of ``|q|^2 = 1`` lifts all entries onto the single degree
    ``2 lmax`` monomial basis. The derivative tables follow by exact exponent
    manipulation. Quaternion normalization projects the radial component
    out of the gradient.

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree of the run.
    derivative : bool, default=False
        Select the derivative of the run with respect to the quaternion.

    Returns
    -------
    WignerTables
        The forward coefficients and exponents have shapes (NW, M) and (M, 4).
        Their derivative tables have shapes (NW, 4, M') and (M', 4).
        Coefficients are fp32 and exponents are int8.
    """
    cached = _RUN_TABLE_CACHE.get(lmax)
    if cached is not None:
        return cached[int(derivative)]
    exps = generate_monomials(4, 2 * lmax)
    dexps = generate_monomials(4, 2 * lmax - 1)
    index = {term: i for i, term in enumerate(dexps)}
    coeff = _run_coefficients(lmax)
    dcoeff = np.empty((len(coeff), 4, len(dexps)), dtype=np.float32)
    for column, powers in enumerate(exps):
        for axis, power in enumerate(powers):
            if power:
                lower = list(powers)
                lower[axis] -= 1
                dcoeff[:, axis, index[tuple(lower)]] = power * coeff[:, column]

    forward = WignerTables(
        torch.from_numpy(coeff.astype(np.float32)),
        torch.tensor(exps, dtype=torch.int8, device="cpu"),
    )
    backward = WignerTables(
        torch.from_numpy(dcoeff),
        torch.tensor(dexps, dtype=torch.int8, device="cpu").reshape(-1, 4),
    )
    if forward.cacheable and backward.cacheable:
        _RUN_TABLE_CACHE[lmax] = forward, backward
    return backward if derivative else forward
