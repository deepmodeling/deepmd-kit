# SPDX-License-Identifier: LGPL-3.0-or-later
"""Polynomial tables for dense and packed Wigner rotations."""

from __future__ import (
    annotations,
)

import torch
from torch._subclasses.fake_tensor import (
    FakeTensor,
)

_RUN_TABLE_CACHE: dict[int, tuple[torch.Tensor, ...]] = {}


def reduced_rows(lmax: int) -> list[int]:
    """Row indices of the packed run: ``m = 0``, then ``m = -1``, then ``m = +1``."""
    rows = [l * l + l for l in range(lmax + 1)]
    rows += [l * l + l - 1 for l in range(1, lmax + 1)]
    rows += [l * l + l + 1 for l in range(1, lmax + 1)]
    return rows


def monomial_exponents(degree: int) -> torch.Tensor:
    """Exponent tuples of every quaternion monomial of the given total degree.

    Returns
    -------
    torch.Tensor
        Exponents with shape (M, 4), int64.
    """
    exps = [
        (a, b, c, degree - a - b - c)
        for a in range(degree + 1)
        for b in range(degree + 1 - a)
        for c in range(degree + 1 - a - b)
    ]
    return torch.tensor(exps, dtype=torch.long, device="cpu")


def monomials(q: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    """Evaluate the monomial basis of quaternions, shape (E, M)."""
    out = torch.ones(q.shape[0], exps.shape[0], dtype=q.dtype, device=q.device)
    for i in range(4):
        powers = q[:, i : i + 1] ** torch.arange(
            int(exps[:, i].max()) + 1, device=q.device, dtype=q.dtype
        )
        out = out * powers[:, exps[:, i]]
    return out


def wigner_samples(lmax: int, n_monomials: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the reference rotation on a reproducible FP64 fit sample."""
    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        WignerDCalculator,
        quaternion_normalize,
    )
    from deepmd.execution.runtime import (
        env,
    )

    generator = torch.Generator().manual_seed(2026)
    n_fit = max(4 * n_monomials, 4096)
    q = quaternion_normalize(
        torch.randn(n_fit, 4, dtype=torch.float64, generator=generator, device="cpu")
    ).to(env.DEVICE)
    d_full, _ = WignerDCalculator(lmax, precision="float64")(q)
    return q, d_full


def wigner_run_tables(lmax: int) -> tuple[torch.Tensor, ...]:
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

    Returns
    -------
    tuple of torch.Tensor
        ``(mono_coeff, dmono_coeff, mono_exp, dmono_exp)`` on the CPU, with
        shapes (NW, M) fp32, (NW, 4, M') fp32, (M, 4) int8 and (M', 4) int8.
    """
    cached = _RUN_TABLE_CACHE.get(lmax)
    if cached is not None:
        return cached
    exps = monomial_exponents(2 * lmax)
    dexps = monomial_exponents(2 * lmax - 1)
    q, d_full = wigner_samples(lmax, exps.shape[0])
    pieces = []
    for r in reduced_rows(lmax):
        l = int(r**0.5)
        pieces.append(d_full[:, r, l * l : l * l + 2 * l + 1])
    run = torch.cat(pieces, dim=1)  # (n_fit, NW)
    coeff = torch.linalg.lstsq(
        monomials(q, exps.to(q.device)), run
    ).solution.cpu()  # (M, NW)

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
    tables = (
        coeff.float().t().contiguous(),
        dcoeff.float().permute(2, 0, 1).contiguous(),
        exps.to(torch.int8).contiguous(),
        dexps.to(torch.int8).contiguous(),
    )
    # Tables built under a tracing mode are fake tensors bound to that trace;
    # only real tables are shared across calls.
    if not any(isinstance(table, FakeTensor) for table in tables):
        _RUN_TABLE_CACHE[lmax] = tables
    return tables
