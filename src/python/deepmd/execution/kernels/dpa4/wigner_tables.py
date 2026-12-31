# SPDX-License-Identifier: LGPL-3.0-or-later
"""Polynomial tables for dense and packed Wigner rotations."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
)

import torch
from torch._subclasses.fake_tensor import (
    FakeTensor,
)

from deepmd.dpmodel.descriptor.dpa4_nn.indexing import (
    build_m_major_index,
)
from deepmd.execution.kernels.dispatch import (
    parameter_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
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


def monomial_exponents(degree: int) -> torch.Tensor:
    """Exponent tuples of every quaternion monomial of the given total degree.

    Returns
    -------
    torch.Tensor
        Exponents with shape (M, 4), int64.
    """
    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        generate_monomials,
    )

    return torch.tensor(generate_monomials(4, degree), dtype=torch.long, device="cpu")


def monomials(q: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    """Evaluate the monomial basis of quaternions, shape (E, M)."""
    # The exponent table lives on the host. Determine the common degree
    # there before transferring the indices to the fit device.
    degree = int(exps.max())
    exps = exps.to(q.device)
    powers = q[:, :, None] ** torch.arange(degree + 1, device=q.device, dtype=q.dtype)
    out = powers[:, 0, exps[:, 0]]
    for i in range(1, 4):
        out = out * powers[:, i, exps[:, i]]
    return out


def wigner_samples(lmax: int, n_monomials: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the reference rotation on a reproducible FP64 fit sample."""
    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        WignerDCalculator,
        quaternion_normalize,
    )

    generator = torch.Generator().manual_seed(2026)
    n_fit = max(4 * n_monomials, 4096)
    q = quaternion_normalize(
        torch.randn(n_fit, 4, dtype=torch.float64, generator=generator, device="cpu")
    ).to(parameter_device())
    d_full, _ = WignerDCalculator(lmax, precision="float64")(q)
    return q, d_full


def wigner_run_tables(lmax: int, *, derivative: bool = False) -> WignerTables:
    """
    Polynomial tables that map a unit quaternion onto the packed Wigner run.

    Every entry of the packed block-diagonal run of degree ``l`` is a
    homogeneous polynomial of degree ``2 l`` in the quaternion; multiplying by
    powers of ``|q|^2 = 1`` lifts all entries onto the single degree
    ``2 lmax`` monomial basis. The coefficients are fitted once per degree in
    fp64 against the reference calculator (residual below 1e-11 across the
    supported degrees), the derivative tables follow by exact exponent
    manipulation, and the extension ambiguity off the unit sphere is
    immaterial because the quaternion normalization upstream projects the
    radial gradient component out.

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree of the run.
    derivative : bool, default=False
        Select the derivative of the same fit with respect to the quaternion.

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
    exps = monomial_exponents(2 * lmax)
    dexps = monomial_exponents(2 * lmax - 1)
    q, d_full = wigner_samples(lmax, exps.shape[0])
    _, rows, columns = zip(*wigner_entries(lmax), strict=True)
    run = d_full[:, rows, columns]
    coeff = torch.linalg.lstsq(monomials(q, exps), run).solution.cpu()  # (M, NW)

    index = {tuple(int(v) for v in e): i for i, e in enumerate(dexps)}
    dcoeff = torch.zeros(
        4, dexps.shape[0], run.shape[1], dtype=torch.float64, device="cpu"
    )
    for m, e in enumerate(exps):
        e = [int(v) for v in e]
        for i in range(4):
            if e[i] > 0:
                lower = list(e)
                lower[i] -= 1
                dcoeff[i, index[tuple(lower)]] += e[i] * coeff[m]

    # The run coefficients are stored slot major so the in-kernel reduction
    # over the basis reads each row contiguously.
    forward = WignerTables(coeff.float().t().contiguous(), exps.to(torch.int8))
    backward = WignerTables(
        dcoeff.float().permute(2, 0, 1).contiguous(), dexps.to(torch.int8)
    )
    if forward.cacheable and backward.cacheable:
        _RUN_TABLE_CACHE[lmax] = forward, backward
    return backward if derivative else forward
