# SPDX-License-Identifier: LGPL-3.0-or-later
"""Newton-Schulz iterations and numerical constants shared by HybridMuon updates."""

import numpy as np
import torch

try:
    from torch.distributed.tensor import (
        DTensor,
        Replicate,
    )
except ImportError:
    DTensor = ()

from .triton_runtime import (
    TRITON_AVAILABLE,
)

# --- Newton-Schulz two-stage iteration schedule (DeepSeek-V4 §2.4) ---
# Fast stage drives singular values close to 1 rapidly; polish stage uses
# exact Newton iteration (a=2, b=-1.5, c=0.5) to stabilize sigma precisely at 1.
# Only the Standard / Flash NS paths use this schedule. The Gram (Polar-
# Express) path is a different orthogonalization recipe and keeps its own
# pre-calibrated 5-step schedule in POLAR_EXPRESS_COEFFICIENTS below.
NS_STEPS_FAST: int = 8
NS_STEPS_POLISH: int = 2
NS_COEFF_FAST: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
NS_COEFF_POLISH: tuple[float, float, float] = (2.0, -1.5, 0.5)

_NS_SCHEDULE = (NS_COEFF_FAST,) * NS_STEPS_FAST + (NS_COEFF_POLISH,) * NS_STEPS_POLISH
NS_EPS: float = 1e-7
# Polar Express coefficients with the safety scaling used in the reference repo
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
# Minimum matrix dimension for flash path to be beneficial.
# Below this threshold, triton kernel launch overhead dominates over compute,
# and cuBLAS (via torch.mm/addmm) is faster for small matrices.
FLASH_MIN_DIM: int = 1024
if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    def _get_autotune_config():  # noqa: ANN202
        return [
            triton.Config(
                {
                    "BLOCK_SIZE_M": blk_m,
                    "BLOCK_SIZE_K": blk_k,
                    "GROUP_SIZE_M": 8,
                },
                num_stages=n_stages,
                num_warps=n_warps,
            )
            for blk_m in [32, 64, 128]
            for blk_k in [32, 64]
            for n_stages in [3, 4, 5]
            for n_warps in [4, 8]
        ]

    @triton.autotune(configs=_get_autotune_config(), key=["M", "K"])
    @triton.jit
    def _mmt_kernel(
        x,  # noqa: ANN001
        y,  # noqa: ANN001
        M,  # noqa: ANN001
        K,  # noqa: ANN001
        stride_xm,  # noqa: ANN001
        stride_xk,  # noqa: ANN001
        stride_ym,  # noqa: ANN001
        stride_yn,  # noqa: ANN001
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ) -> None:
        """Compute y = x @ x.T, exploiting symmetry (upper triangle only)."""
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        # Skip lower triangle — mirror from upper triangle instead
        if pid_m > pid_n:
            return

        offs_xm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_xn = (pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = x + (offs_xm[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        b_ptrs = x + (offs_xn[:, None] * stride_xm + offs_k[None, :] * stride_xk)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_M), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            accumulator = tl.dot(a, tl.permute(b, (1, 0)), accumulator)
            a_ptrs += BLOCK_SIZE_K * stride_xk
            b_ptrs += BLOCK_SIZE_K * stride_xk

        c = accumulator.to(x.dtype.element_ty)
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        c_ptrs = y + stride_ym * offs_cm[:, None] + stride_yn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
        tl.store(c_ptrs, c, mask=c_mask)

        # Transpose-and-copy: mirror upper triangle to lower
        if pid_m < pid_n:
            ct_ptrs = y + stride_ym * offs_cn[:, None] + stride_yn * offs_cm[None, :]
            ct_mask = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
            tl.store(ct_ptrs, tl.permute(c, (1, 0)), mask=ct_mask)

    def _matmul_transpose_assign(d_in: torch.Tensor, d_out: torch.Tensor) -> None:
        """Compute d_out = d_in @ d_in.T using triton symmetric matmul kernel."""
        d_in = d_in.contiguous()
        M, K = d_in.shape
        grid = lambda META: (  # noqa: E731
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(M, META["BLOCK_SIZE_M"]),
        )
        with torch.cuda.device(d_in.device.index):
            _mmt_kernel[grid](
                d_in,
                d_out,
                M,
                K,
                d_in.stride(0),
                d_in.stride(1),
                d_out.stride(0),
                d_out.stride(1),
            )


# ============================================================================
# Flash Newton-Schulz orthogonalization (triton-accelerated)
# ============================================================================


def _flash_newton_schulz_orth(
    G: torch.Tensor,
    buf1: torch.Tensor,
    buf2: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonalize a 2D matrix via two-stage Newton-Schulz with triton-accelerated
    symmetric matmul. Mathematically equivalent to ``_newton_schulz_orth``
    (same DeepSeek-V4 hybrid schedule: ``NS_STEPS_FAST`` fast iters followed
    by ``NS_STEPS_POLISH`` polish iters).

    Parameters
    ----------
    G : torch.Tensor
        Input 2D gradient/update matrix with shape (m, n).
    buf1 : torch.Tensor
        Pre-allocated buffer with shape (M, M) where M = min(m, n), in bfloat16.
    buf2 : torch.Tensor
        Pre-allocated buffer with shape (M, M) where M = min(m, n), in bfloat16.

    Returns
    -------
    torch.Tensor
        Orthogonalized matrix in bfloat16 with shape (m, n).
    """
    # === Step 1. Cast to bf16 and transpose tall matrices ===
    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    # === Step 2. Normalize Frobenius norm to at most 1 ===
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    X = flash_iteration(X, buf1, buf2)
    return X.mT if transposed else X


def flash_iteration(
    X: torch.Tensor, buf1: torch.Tensor, buf2: torch.Tensor
) -> torch.Tensor:
    """Apply symmetric products to one normalized wide matrix."""
    for a, b, c in _NS_SCHEDULE:
        _matmul_transpose_assign(X, buf1)
        _matmul_transpose_assign(buf1, buf2)
        X = a * X + (b * buf1 + c * buf2) @ X
    return X


def _newton_schulz_orth(
    G: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonalize a 2D matrix via two-stage Newton-Schulz iteration.

    Mathematical formulation:
        X_0 = G / ||G||_F
        X_{k+1} = a*X_k + (b*A_k + c*A_k^2) @ X_k,  where A_k = X_k @ X_k^T

    Two-stage schedule (DeepSeek-V4 §2.4):
        * Fast stage (``NS_STEPS_FAST`` iters, ``NS_COEFF_FAST``):
          a=3.4445, b=-4.7750, c=2.0315 — rapid convergence to sigma ≈ 1.
        * Polish stage (``NS_STEPS_POLISH`` iters, ``NS_COEFF_POLISH``):
          a=2, b=-1.5, c=0.5 — exact Newton iteration pinning sigma to 1.
    """
    return _batched_newton_schulz_orth(G.unsqueeze(0)).squeeze(0)


def _batched_newton_schulz_orth(
    G: torch.Tensor,
) -> torch.Tensor:
    """
    Orthogonalize a batch of matrices via two-stage Newton-Schulz iteration.

    Uses the same DeepSeek-V4 hybrid schedule as ``_newton_schulz_orth``:
    ``NS_STEPS_FAST`` fast iters with ``NS_COEFF_FAST`` followed by
    ``NS_STEPS_POLISH`` polish iters with ``NS_COEFF_POLISH``.

    Parameters
    ----------
    G : torch.Tensor
        Input tensor with shape (B, m, n), where B is batch size.

    Returns
    -------
    torch.Tensor
        Orthogonalized tensor in bfloat16 with shape (B, m, n).
    """
    # === Step 1. Validate and prepare matrix orientation ===
    if G.ndim != 3:
        raise ValueError("Batched Newton-Schulz expects a 3D tensor (B, m, n).")

    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    # === Step 2. Normalize each slice by Frobenius norm ===
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    X = standard_iteration(X)
    return X.mT if transposed else X


def standard_iteration(
    X: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Write the last Newton-Schulz product directly into the wide output."""
    for step, (a, b, c) in enumerate(_NS_SCHEDULE):
        gram = torch.bmm(X, X.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        target = out if step == len(_NS_SCHEDULE) - 1 else None
        X = torch.baddbmm(X, poly, X, beta=a, out=target)
    return X


class _GramNewtonSchulzOrthogonalizer:
    """
    Orthogonalize rectangular matrices with the fixed Gram Newton-Schulz setup
    used by HybridMuon.
    """

    def __init__(self) -> None:
        self.ns_epsilon = float(NS_EPS)
        self.ns_coefficients = POLAR_EXPRESS_COEFFICIENTS
        self._restart_iteration_set = frozenset((2,))
        # The identity coefficient rounds to the iteration dtype before addition.
        self._diagonal = [float(np.float16(a)) for a, _, _ in self.ns_coefficients]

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
        X = X.to(torch.float32)

        # === Step 3. Work on the wide-matrix orientation ===
        should_transpose = X.size(-2) > X.size(-1)
        if should_transpose:
            X = X.mT

        # === Step 4. Run Gram Newton-Schulz in float16 ===
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + self.ns_epsilon)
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
        for idx, (coef_a, coef_b, coef_c) in enumerate(self.ns_coefficients):
            if idx in self._restart_iteration_set:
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
            if (
                idx < len(self.ns_coefficients) - 1
                and idx + 1 not in self._restart_iteration_set
            ):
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
                local.diagonal(dim1=-2, dim2=-1).add_(self._diagonal[idx])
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
