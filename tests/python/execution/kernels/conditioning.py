# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare fused and eager results against a float64 reference.

Divide each maximum absolute error by max(1, max(abs(reference64))).
Each draw uses its own eager error and the machine epsilon of the working
dtype. For a sum of independent contributions the error scale also includes
the root sum of squared residuals before cancellation.
"""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )


# Independent draws reduce the sensitivity to extremes of small tensors.
DRAW_SEEDS = (11, 2027, 40529)


@dataclass(frozen=True)
class Deviation:
    """The distance of one quantity from the float64 ground truth.

    Attributes
    ----------
    name : str
        Quantity label, used in assertion messages.
    eager : float
        Error of the eager reference relative to the ground-truth scale.
    fused : float
        Error of the fused operator relative to the same scale.
    bound : float
        Largest fused error the comparison accepts.
    """

    name: str
    eager: float
    fused: float
    bound: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (self.eager, self.fused, self.bound)):
            raise AssertionError(f"Non-finite deviation: {self!r}")

    @property
    def ok(self) -> bool:
        """Whether the fused error stayed within the accepted bound."""
        return self.fused <= self.bound

    def __str__(self) -> str:
        verdict = "ok" if self.ok else "FAIL"
        return (
            f"{self.name}: fused-vs-fp64 {self.fused:.3e} "
            f"eager-vs-fp64 {self.eager:.3e} bound {self.bound:.3e} [{verdict}]"
        )


def deviations(
    names: Sequence[str],
    gold: Sequence[torch.Tensor],
    eager: Sequence[torch.Tensor],
    fused: Sequence[torch.Tensor],
    *,
    factor: float,
    sum_rows: tuple[str, ...] = (),
    working_dtype: torch.dtype,
    project: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
) -> list[Deviation]:
    """
    Measure how far the eager and fused evaluations sit from the ground truth.

    Parameters
    ----------
    names : Sequence[str]
        Quantity labels, one per tensor in the three sequences.
    gold : Sequence[torch.Tensor]
        The quantities evaluated in float64.
    eager : Sequence[torch.Tensor]
        The eager reference evaluated in the working precision.
    fused : Sequence[torch.Tensor]
        The fused operator evaluated in the working precision.
    factor : float
        Multiple of the eager error still attributed to reduction order.
    sum_rows : tuple[str, ...], optional
        Quantities whose reference gradients are separate contributions
        to a shared parameter. The fused result must equal their sum to
        the precision of that reduction.
    working_dtype : torch.dtype
        Precision of the eager and fused evaluations. Its machine epsilon
        sets the lower limit on the bound for every quantity.
    project : Callable, optional
        Restriction applied to both sides before comparing, for quantities
        defined only on a subdomain (a gradient the kernels populate on the
        structural support of a block-diagonal operand, say). Receives the
        quantity name and tensor.

    Returns
    -------
    list of Deviation
        One entry per quantity, in the order given.
    """
    if project is None:

        def project(name: str, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

    epsilon = float(torch.finfo(working_dtype).eps)
    measured = []
    for name, truth, ref, got in zip(names, gold, eager, fused, strict=True):
        assert truth.shape == ref.shape, name
        shape = truth.shape[1:] if name in sum_rows else truth.shape
        assert got.shape == shape, name
        truth, ref, got = (project(name, t) for t in (truth, ref, got))
        scatter = 0.0
        residual = ref - truth
        if name in sum_rows:
            # For independent row errors the root sum of squares estimates
            # the scatter of the total. The signed sum also detects coherent
            # error, but can vanish by cancellation on a particular draw.
            truth = truth.sum(0)
            scatter = torch.linalg.vector_norm(residual, dim=0).max().item()
            residual = residual.sum(0)
        # The scale floor keeps a quantity that is identically zero (an
        # inactive gradient slot) from turning rounding into a large relative
        # error.
        scale = truth.abs().max().clamp_min(1.0).item()
        eager_error = residual.abs().max().item() / scale
        measured.append(
            Deviation(
                name=name,
                eager=eager_error,
                fused=(got - truth).abs().max().item() / scale,
                bound=max(factor * max(eager_error, scatter / scale), epsilon),
            )
        )
    return measured


def assert_conditioned(
    measured: Sequence[Deviation], *, seed: int | None = None
) -> None:
    """
    Fail with the full deviation table when any quantity exceeds its bound.

    Parameters
    ----------
    measured : Sequence[Deviation]
        Deviations produced by :func:`deviations`.
    seed : int, optional
        The random draw that produced the deviations.

    Raises
    ------
    AssertionError
        If any deviation exceeds its bound.
    """
    failures = [entry for entry in measured if not entry.ok]
    if failures:
        context = "" if seed is None else f" for seed {seed}"
        table = "\n".join(f"  {entry}" for entry in measured)
        raise AssertionError(
            f"{len(failures)} quantities exceed the eager conditioning{context}:\n{table}"
        )


def grad_chain(
    outputs: torch.Tensor,
    leaves: Sequence[torch.Tensor],
    cotangent: torch.Tensor,
    second_cotangents: Sequence[tuple[int, torch.Tensor]] = (),
) -> tuple[torch.Tensor, ...]:
    """
    Evaluate a quantity together with its first and second-order projections.

    The projections reproduce what a force loss asks of an operator: the first
    order supplies the parameter gradients, and the second order differentiates
    a selected subset of them again, since their producers sit on the
    coordinate graph.

    Parameters
    ----------
    outputs : torch.Tensor
        The operator output.
    leaves : Sequence[torch.Tensor]
        The differentiation targets, in reporting order.
    cotangent : torch.Tensor
        Cotangent contracted with ``outputs`` to form the first-order scalar.
    second_cotangents : Sequence[tuple[int, torch.Tensor]]
        Pairs of (leaf index, cotangent) contracted with the first-order
        gradients to form the second-order scalar. Empty skips the second
        order.

    Returns
    -------
    tuple of torch.Tensor
        The output, the first-order gradients, and (when a second order was
        requested) the second-order gradients, all cast to float64. Gradients
        the second order leaves untouched are reported as explicit zeros.
    """
    assert outputs.shape == cotangent.shape
    create_graph = bool(second_cotangents)
    first = torch.autograd.grad(
        (outputs.double() * cotangent).sum(), leaves, create_graph=create_graph
    )
    if not create_graph:
        return (outputs.double(), *(g.double() for g in first))
    scalar = sum(
        (first[index].double() * cot.reshape_as(first[index])).sum()
        for index, cot in second_cotangents
    )
    second = torch.autograd.grad(scalar, leaves, allow_unused=True)
    return (
        outputs.double(),
        *(g.double() for g in first),
        *(
            (torch.zeros_like(leaf) if g is None else g).double()
            for g, leaf in zip(second, leaves, strict=True)
        ),
    )
