# SPDX-License-Identifier: LGPL-3.0-or-later
"""HybridMuon matrix iterations and slice-wise momentum damping."""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

try:
    from torch.distributed.tensor import (
        DTensor,
        Replicate,
    )
except ImportError:
    DTensor = ()

from deepmd.execution.kernels.dispatch import (
    triton_available,
)

from . import (
    dense_cuda,
)

if TYPE_CHECKING:
    from .gpu.nv.hybrid_muon import (
        CudaMuon,
    )


@dataclass(frozen=True, slots=True)
class MuonMatrix:
    """A parameter and its active matrix slices in the original orientation."""

    param: torch.Tensor
    batch_size: int
    rows: int
    cols: int
    momentum: torch.Tensor
    score: torch.Tensor | None
    scale: float
    gram: bool


@dataclass(frozen=True, slots=True)
class MuonGroup:
    """Active tensors and live update options of one optimizer group."""

    group: dict[str, Any]
    adam: list[torch.Tensor]
    decay: list[torch.Tensor]
    averages: list[torch.Tensor]
    squares: list[torch.Tensor]
    corrections: tuple[list[torch.Tensor], list[torch.Tensor]]
    muon: list[MuonMatrix]
    matrix_capacity: int

    @property
    def adam_factor(self) -> float:
        adjust = self.group["lr_adjust"]
        return 1.0 if adjust <= 0 else 1.0 / adjust


class MuonKernels:
    """Own matrix iterations and lazily bind compatible CUDA updates."""

    def __init__(self, *, flash: bool, use_cuda_graph: bool) -> None:
        self.standard = StandardNewtonSchulz(flash)
        self.gram = GramNewtonSchulz()
        self._use_cuda_graph = use_cuda_graph
        self._cuda: CudaMuon | None = None

    def invalidate(self) -> None:
        """Release address tables and workspaces after a change in binding."""
        if self._cuda is not None:
            self._cuda.clear()
        else:
            self.standard.buffers.clear()

    def cuda(
        self, parameters: tuple[torch.Tensor, ...], grads: tuple[torch.Tensor, ...]
    ) -> CudaMuon | None:
        """Select the fused path only for uniformly typed contiguous tensors."""
        if not grads or not triton_available(grads[0].device):
            return None
        device, dtype = grads[0].device, grads[0].dtype
        if not all(dense_cuda(p, device) and p.dtype == dtype for p in parameters):
            return None
        if not all(dense_cuda(g, device) and g.dtype == dtype for g in grads):
            return None
        if self._cuda is None:
            from .gpu.nv.hybrid_muon import (
                CudaMuon,
            )

            self._cuda = CudaMuon(self.standard, self.gram, self._use_cuda_graph)
        return self._cuda


ADAM_EPS = 1e-20
# The fast stage drives singular values towards one. The final two steps use
# the exact Newton iteration (DeepSeek-V4 §2.4). Standard and Flash products
# share this schedule. Gram iteration uses the five Polar Express steps.
NS_STEPS_FAST: int = 8
NS_STEPS_POLISH: int = 2
NS_COEFF_FAST: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
NS_COEFF_POLISH: tuple[float, float, float] = (2.0, -1.5, 0.5)

NS_SCHEDULE = (NS_COEFF_FAST,) * NS_STEPS_FAST + (NS_COEFF_POLISH,) * NS_STEPS_POLISH
NS_EPS: float = 1e-7
# Reserve exponent range for the Frobenius norm. A tensor indexed by
# signed int64 has fewer than 2**64 elements, hence its norm is at most
# 2**32 times the maximum magnitude. Binary scaling preserves the rounding
# of normal values and the normalization thresholds scale with the input.
NS_SCALE: float = 2.0**-32
# Polar Express applies safety scaling to the polynomial argument.
_GRAM_NS_UNMODIFIED_POLAR_EXPRESS_COEFFICIENTS: tuple[
    tuple[float, float, float], ...
] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
GRAM_NS_SAFETY_FACTOR: float = 1.05
POLAR_EXPRESS_COEFFICIENTS: tuple[tuple[float, float, float], ...] = tuple(
    (
        a / GRAM_NS_SAFETY_FACTOR,
        b / GRAM_NS_SAFETY_FACTOR**3,
        c / GRAM_NS_SAFETY_FACTOR**5,
    )
    for a, b, c in _GRAM_NS_UNMODIFIED_POLAR_EXPRESS_COEFFICIENTS
)
_GRAM_RESTART = 2
# The identity coefficient rounds to the iteration dtype before addition.
_GRAM_DIAGONAL = tuple(float(np.float16(a)) for a, _, _ in POLAR_EXPRESS_COEFFICIENTS)
# For smaller matrices, cuBLAS avoids the symmetric kernel launch overhead.
FLASH_MIN_DIM: int = 1024


class StandardNewtonSchulz:
    """Orthogonalize matrices in BF16, with optional symmetric products."""

    def __init__(self, flash: bool) -> None:
        self.flash = flash
        self.buffers: dict[
            tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def __call__(self, G: torch.Tensor, *, allow_flash: bool) -> torch.Tensor:
        """Normalize updates with shape (batch, m, n) and restore their orientation."""
        X = (G.float() * NS_SCALE).to(torch.bfloat16)
        transposed = X.size(-2) > X.size(-1)
        if transposed:
            X = X.mT
        norm = torch.linalg.vector_norm(
            X, dim=(-2, -1), keepdim=True, dtype=torch.float64
        )
        X = X / norm.clamp_min(NS_EPS * NS_SCALE).to(X.dtype)
        X = self.iterate(X, allow_flash=allow_flash and dense_cuda(G, G.device))
        return X.mT if transposed else X

    def iterate(
        self,
        X: torch.Tensor,
        *,
        allow_flash: bool,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the same polynomial schedule to normalized wide matrices.

        Each update is a*X + (b*A + c*A²) @ X for A = X @ X.T. A single large
        matrix can use triangular products when native BF16 dots are available.
        """
        batch, m, _ = X.shape
        if (
            self.flash
            and allow_flash
            and batch == 1
            and m >= FLASH_MIN_DIM
            and triton_available(X.device)
            and torch.cuda.get_device_capability(X.device)[0] >= 8
        ):
            from .gpu.nv.flash_muon import (
                flash_iteration,
            )

            key = (m, X.device)
            if key not in self.buffers:
                self.buffers[key] = (X.new_empty((m, m)), X.new_empty((m, m)))
            result = flash_iteration(X[0], *self.buffers[key], NS_SCHEDULE)
            result = result.unsqueeze(0)
            return result if out is None else out.copy_(result)

        for step, (a, b, c) in enumerate(NS_SCHEDULE):
            gram = torch.bmm(X, X.mT)
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            target = out if step == len(NS_SCHEDULE) - 1 else None
            X = torch.baddbmm(X, poly, X, beta=a, out=target)
        return X


class GramNewtonSchulz:
    """
    Orthogonalize rectangular matrices with the fixed Gram Newton-Schulz setup
    used by HybridMuon.
    """

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """
        Orthogonalize a tensor of rectangular matrices.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor with shape ``(m, n)``, ``(batch, m, n)``, or any tensor
            whose last two dimensions are matrix dimensions.

        Returns
        -------
        torch.Tensor
            Orthogonalized tensor with the same shape and dtype as ``X``.
        """
        # === Step 1. Canonicalize leading batch dimensions ===
        original_shape = X.shape
        if X.ndim == 2:
            X = X.unsqueeze(0)
        elif X.ndim > 3:
            X = X.reshape(-1, *X.shape[-2:])

        # === Step 2. Normalize in float32 before Gram iteration ===
        original_dtype = X.dtype
        X = X.float() * NS_SCALE

        # === Step 3. Work on the wide-matrix orientation ===
        should_transpose = X.size(-2) > X.size(-1)
        if should_transpose:
            X = X.mT

        # === Step 4. Run Gram Newton-Schulz in float16 ===
        norm = torch.linalg.vector_norm(
            X, dim=(-2, -1), keepdim=True, dtype=torch.float64
        )
        X = X / (norm.float() + NS_EPS * NS_SCALE)
        X = X.to(torch.float16)
        X = self.iterate([X])[0]

        # === Step 5. Restore original orientation and dtype ===
        if should_transpose:
            X = X.mT

        return X.to(original_dtype).reshape(original_shape)

    @staticmethod
    def _gram(blocks: list[torch.Tensor], sizes: list[int]) -> torch.Tensor:
        """Keep independent batch shards and form complete square matrices."""
        if len(blocks) == 1:
            gram = torch.bmm(blocks[0], blocks[0].mT)
            if isinstance(gram, DTensor):
                placements = [
                    p if p.is_shard(0) else Replicate() for p in gram.placements
                ]
                gram = gram.redistribute(placements=placements)
            return gram
        m = blocks[0].shape[1]
        gram = blocks[0].new_empty((sum(sizes), m, m))
        for x, g in zip(blocks, gram.split(sizes), strict=True):
            torch.bmm(x, x.mT, out=g)
        return gram

    def iterate(
        self, blocks: list[torch.Tensor], outputs: list[torch.Tensor] | None = None
    ) -> list[torch.Tensor]:
        """Share the square Gram iteration across normalized rectangular batches.

        Each block contains matrices of shape (m, n) with a common m and
        block-specific n. Only the Gram construction, restart and final
        projection depend on n.
        """
        sizes = [x.shape[0] for x in blocks]

        def project(
            transform: torch.Tensor, out: list[torch.Tensor] | None = None
        ) -> list[torch.Tensor]:
            pieces = (transform,) if len(blocks) == 1 else transform.split(sizes)
            if out is None:
                return [torch.bmm(q, x) for q, x in zip(pieces, blocks, strict=True)]
            for q, x, y in zip(pieces, blocks, out, strict=True):
                torch.bmm(q, x, out=y)
            return out

        transform = None
        for idx, (coef_a, coef_b, coef_c) in enumerate(POLAR_EXPRESS_COEFFICIENTS):
            if idx == _GRAM_RESTART:
                blocks = project(transform)
                transform = None
            if transform is None:
                gram_matrix = self._gram(blocks, sizes)

            # The square polynomial is shared across all widths.
            poly = torch.baddbmm(
                gram_matrix,
                gram_matrix,
                gram_matrix,
                beta=coef_b,
                alpha=coef_c,
            )
            if idx < len(POLAR_EXPRESS_COEFFICIENTS) - 1 and idx + 1 != _GRAM_RESTART:
                # RZ_k = a * R_k + R_k @ Z_k
                gram_poly = torch.baddbmm(
                    gram_matrix,
                    gram_matrix,
                    poly,
                    beta=coef_a,
                    alpha=1.0,
                )
                # R_{k+1} = a * RZ_k + Z_k @ RZ_k
                gram_matrix = torch.baddbmm(
                    gram_poly,
                    poly,
                    gram_poly,
                    beta=coef_a,
                    alpha=1.0,
                )

            # The Gram recurrence reads the unshifted polynomial before
            # the restart transform takes ownership of its storage.
            if transform is None:
                # Q_k = Z_k + a * I
                transform = poly
                # A distributed diagonal can be a copy even on a batch shard.
                # Every local square is complete, so its diagonal aliases storage.
                local = poly.to_local() if isinstance(poly, DTensor) else poly
                local.diagonal(dim1=-2, dim2=-1).add_(_GRAM_DIAGONAL[idx])
            else:
                # Q_k = Q_{k-1} @ (Z_k + a * I) = a * Q_{k-1} + Q_{k-1} @ Z_k
                transform = torch.baddbmm(
                    transform,
                    transform,
                    poly,
                    beta=coef_a,
                    alpha=1.0,
                )

        # The final transform acts independently on each rectangular batch.
        return project(transform, outputs)


# Magma-lite rescales the sigmoid over the range of cosine similarities.
MAGMA_TAU: float = 2.0
MAGMA_EMA_DECAY: float = 0.9
MAGMA_MIN_SCALE: float = 0.1
MAGMA_EPS: float = 1e-12
MAGMA_SIGMOID_MIN: float = 1.0 / (1.0 + math.exp(1.0 / MAGMA_TAU))
MAGMA_SIGMOID_MAX: float = 1.0 / (1.0 + math.exp(-1.0 / MAGMA_TAU))


def _damping_dims(shape: torch.Size, slices: int) -> tuple[int, ...] | None:
    """Return trailing reduction axes whose leading axes form ``slices``."""
    batch = 1
    for split, size in enumerate(shape):
        if batch == slices:
            return tuple(range(split, len(shape)))
        batch *= size
    return None


def damping(
    momentum: torch.Tensor, grad: torch.Tensor, score: torch.Tensor
) -> torch.Tensor:
    """Advance the alignment EMA independently for each matrix slice."""
    dims = _damping_dims(momentum.shape, score.numel())
    if dims is None or grad.shape != momentum.shape:
        if isinstance(momentum, DTensor):
            replicated = (Replicate(),) * momentum.device_mesh.ndim
            if momentum.placements != replicated:
                momentum = momentum.redistribute(
                    device_mesh=momentum.device_mesh, placements=replicated
                )
        if isinstance(grad, DTensor):
            replicated = (Replicate(),) * grad.device_mesh.ndim
            if grad.placements != replicated:
                grad = grad.redistribute(
                    device_mesh=grad.device_mesh, placements=replicated
                )
        momentum = momentum.reshape(score.numel(), -1)
        grad = grad.reshape_as(momentum)
        dims = (1,)
    # FP64 covers products and sums of any finite FP32 inputs. Keeping
    # the dot product and both norms in this range also preserves the
    # absolute floor when only one of the vectors is small.
    m, g = momentum.double(), grad.double()
    dot = (m * g).sum(dim=dims)
    denom = (
        torch.linalg.vector_norm(m, dim=dims) * torch.linalg.vector_norm(g, dim=dims)
    ).clamp_min(MAGMA_EPS)
    cosine = (dot / denom).float().clamp(-1.0, 1.0)
    raw = (
        (torch.sigmoid(cosine / MAGMA_TAU) - MAGMA_SIGMOID_MIN)
        / (MAGMA_SIGMOID_MAX - MAGMA_SIGMOID_MIN)
    ).clamp(0.0, 1.0)
    if raw.shape != score.shape:
        if isinstance(raw, DTensor):
            replicated = (Replicate(),) * raw.device_mesh.ndim
            if raw.placements != replicated:
                raw = raw.redistribute(
                    device_mesh=raw.device_mesh, placements=replicated
                )
        raw = raw.reshape(score.shape)
    if (
        isinstance(score, DTensor)
        and isinstance(raw, DTensor)
        and raw.placements != score.placements
    ):
        raw = raw.redistribute(
            device_mesh=score.device_mesh, placements=score.placements
        )
    score.mul_(MAGMA_EMA_DECAY).add_(raw, alpha=1.0 - MAGMA_EMA_DECAY)
    return MAGMA_MIN_SCALE + (1.0 - MAGMA_MIN_SCALE) * score
