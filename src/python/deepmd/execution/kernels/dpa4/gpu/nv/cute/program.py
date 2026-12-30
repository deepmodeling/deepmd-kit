# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
"""Shared layout, device arithmetic and launch conventions for CuTe SO(2)."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import torch

from deepmd.execution.kernels.dispatch import (
    backend_device,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.math as cmath
    from cutlass.cute.runtime import (
        from_dlpack,
    )

    SEZM_CUTE_AVAILABLE = True
except (ImportError, OSError):  # pragma: no cover - optional CUDA libraries
    SEZM_CUTE_AVAILABLE = False


LMAX = 3
MMAX = 1
N_GATED = 2
D = (LMAX + 1) ** 2
DM = 1 + (1 + 2 * MMAX) * LMAX
_SMEM_ALIGN = 16
_FLOAT_BYTES = 4
_MAX_GRID_Y = 65535
_MIN_SM_MAJOR = 8


@dataclass(frozen=True)
class TileSpec:
    """Static CTA launch and shared-memory layout parameters for one direction."""

    bucket: int
    threads: int
    rb: int
    rn: int
    state_buffers: int
    gate_buffers: int


FORWARD_TILE = TileSpec(
    bucket=32,
    threads=1024,
    rb=4,
    rn=4,
    state_buffers=2,
    gate_buffers=1,
)
BACKWARD_TILE = TileSpec(
    bucket=16,
    threads=512,
    rb=4,
    rn=4,
    state_buffers=4,
    gate_buffers=2,
)


def _align_up(size: int, alignment: int = _SMEM_ALIGN) -> int:
    """Round a byte allocation up to ``alignment``."""
    return (size + alignment - 1) // alignment * alignment


def block_widths(cf: int) -> tuple[int, int]:
    """Return the channel widths of the ``m = 0`` and ``|m| = 1`` SO(2) blocks."""
    first = (LMAX + 1) * cf
    return (first, DM * cf - first)


def scratch_floats(cf: int, tile: TileSpec) -> int:
    """Return the float32 scratch capacity shared by weights and gate projections."""
    widths = block_widths(cf)
    gate_out = LMAX * cf
    return max(
        max(width * width for width in widths),
        (cf + tile.gate_buffers * tile.bucket) * gate_out,
    )


def shared_memory_bytes(cf: int, tile: TileSpec) -> int:
    """Return the static shared memory required per CTA in bytes.

    Each state buffer holds ``bucket * DM * cf`` float32 elements and the
    shared scratch holds ``scratch_floats(cf, tile)`` float32 elements, each
    aligned to 16 bytes to match ``SmemAllocator.allocate_tensor(..., 16)``.
    """
    state_bytes = _align_up(tile.bucket * DM * cf * _FLOAT_BYTES)
    scratch_bytes = _align_up(scratch_floats(cf, tile) * _FLOAT_BYTES)
    return tile.state_buffers * state_bytes + scratch_bytes


def tile_supported(cf: int, n_focus: int, tile: TileSpec) -> bool:
    """Return whether ``(cf, n_focus)`` satisfies the static microtile and grid constraints."""
    if (
        cf <= 0
        or n_focus <= 0
        or n_focus > _MAX_GRID_Y
        or tile.bucket <= 0
        or tile.threads <= 0
        or tile.rb <= 0
        or tile.rn <= 0
        or tile.state_buffers <= 0
        or tile.gate_buffers <= 0
    ):
        return False
    if tile.bucket % tile.rb != 0:
        return False
    return all(width % tile.rn == 0 for width in block_widths(cf))


def validate_program_shape(cf: int, n_focus: int, tile: TileSpec) -> None:
    """Raise ``ValueError`` if ``(cf, n_focus)`` violates the program tile constraints."""
    if not tile_supported(cf, n_focus, tile):
        raise ValueError(
            "unsupported CuTe SO(2) program shape: "
            f"cf={cf}, n_focus={n_focus}, tile={tile}, block_widths={block_widths(cf)}"
        )


def device_resource_limits(
    device: torch.device | str | None = None,
) -> tuple[int, int] | None:
    """Return ``(max_shared_memory_bytes, max_threads_per_block)`` for a live NVIDIA GPU.

    Returns ``None`` when no live NVIDIA GPU satisfying the minimum compute
    capability is available to validate static CTA resources.
    """
    target = backend_device(device)
    if not is_nvidia(target) or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(target)
    if getattr(props, "major", _MIN_SM_MAJOR) < _MIN_SM_MAJOR:
        return None
    max_smem = int(
        getattr(props, "shared_memory_per_block_optin", 0)
        or getattr(props, "shared_memory_per_block", 0)
    )
    max_threads = int(getattr(props, "max_threads_per_block", 0))
    if max_smem <= 0 or max_threads <= 0:
        return None
    return max_smem, max_threads


def program_supported_on_device(
    cf: int,
    n_focus: int,
    tile: TileSpec,
    device: torch.device | str | None = None,
) -> bool:
    """Return whether one CuTe program fits the static resources of ``device``."""
    if not tile_supported(cf, n_focus, tile):
        return False
    limits = device_resource_limits(device)
    if limits is None:
        return False
    max_smem, max_threads = limits
    return shared_memory_bytes(cf, tile) <= max_smem and tile.threads <= max_threads


def value_path_supported_on_device(
    cf: int,
    n_focus: int,
    device: torch.device | str | None = None,
) -> bool:
    """Return whether both forward and backward CuTe programs fit ``device``."""
    if not (
        tile_supported(cf, n_focus, FORWARD_TILE)
        and tile_supported(cf, n_focus, BACKWARD_TILE)
    ):
        return False
    limits = device_resource_limits(device)
    if limits is None:
        return False
    max_smem, max_threads = limits
    return all(
        shared_memory_bytes(cf, tile) <= max_smem and tile.threads <= max_threads
        for tile in (FORWARD_TILE, BACKWARD_TILE)
    )


def validate_device_launch(
    cf: int,
    n_focus: int,
    tile: TileSpec,
    device: torch.device,
) -> None:
    """Raise ``RuntimeError`` before compiling or launching an unsupported CTA shape."""
    validate_program_shape(cf, n_focus, tile)
    limits = device_resource_limits(device)
    if limits is None:
        raise RuntimeError(
            f"CuTe SO(2) kernel requires a live NVIDIA sm_{_MIN_SM_MAJOR}0+ GPU, "
            f"got {device}"
        )
    max_smem, max_threads = limits
    needed_smem = shared_memory_bytes(cf, tile)
    if needed_smem > max_smem or tile.threads > max_threads:
        raise RuntimeError(
            "CuTe SO(2) program exceeds target GPU CTA limits: "
            f"cf={cf}, smem={needed_smem} B (limit {max_smem} B), "
            f"threads={tile.threads} (limit {max_threads})"
        )


@dataclass(frozen=True)
class PackedWeights:
    """Contiguous operands shared by both directions of the CuTe value path."""

    so2_w: torch.Tensor  # (L, F, D_m*Cf, D_m*Cf)
    gate_w: torch.Tensor  # (n_gated, F, Cf, lmax*Cf)
    channel_basis: torch.Tensor  # (C_wide,)
    expand: torch.Tensor  # (D_m - 1,)


if SEZM_CUTE_AVAILABLE:

    class ValueProgram:
        """Two gated residual layers followed by one residual linear layer.

        Each CTA processes one bucket of edges in one focus stream. Each
        thread accumulates an rb by rn microtile of a single |m| block.
        """

        def __init__(
            self,
            cf: int,
            n_focus: int,
            *,
            bucket: int,
            threads: int,
            rb: int,
            rn: int,
            state_buffers: int,
            gate_buffers: int,
        ) -> None:
            tile = TileSpec(
                bucket=bucket,
                threads=threads,
                rb=rb,
                rn=rn,
                state_buffers=state_buffers,
                gate_buffers=gate_buffers,
            )
            validate_program_shape(cf, n_focus, tile)
            self.cf, self.nf = cf, n_focus
            self.tile = tile
            self._B, self._T, self._RB, self._RN = bucket, threads, rb, rn
            self.D = D
            self.Dm = DM
            self.gate_out = LMAX * cf
            self.FLAT = self.Dm * cf
            # The m=0 block includes the scalar. Both signs of m=1 share
            # the second block, which contains only non-scalar coefficients.
            first, second = block_widths(cf)
            self._blocks = [(0, first), (first, second)]
            # The weight tile and gate projection reuse the same scratch.
            # Backward keeps both the sigmoid and its logit gradient.
            self._scr = scratch_floats(cf, tile)
            self.smem_bytes = shared_memory_bytes(cf, tile)

        @cute.jit
        def _rotate(self, mX, mSrc, mDtoM, rotated, n_edge, e0, focus, tidx):
            """Gather source nodes and rotate into the edge frame.

            Partial buckets read the last physical edge for padding lanes.
            The caller crops outputs and supplies zero upstream gradients there.
            """
            D = cutlass.const_expr(self.D)
            CF = cutlass.const_expr(self.cf)
            FLAT = cutlass.const_expr(self.FLAT)
            B = cutlass.const_expr(self._B)
            T = cutlass.const_expr(self._T)
            i = tidx
            while i < B * FLAT:
                b = i // FLAT
                rem = i % FLAT
                dm = rem // CF
                c = rem % CF
                e = e0 + b
                eq = e if e < n_edge else n_edge - 1
                src = mSrc[eq]
                acc = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(D):
                    acc += mDtoM[eq, dm, k] * mX[src, k, focus * CF + c]
                rotated[b, rem] = acc
                i += T
            cute.arch.sync_threads()

        @cute.jit
        def _mix(self, rotated, mKc, mCB, mixed, n_edge, e0, focus, tidx):
            """Apply the radial degree kernel and its rank-one channel basis."""
            Dm = cutlass.const_expr(self.Dm)
            CF = cutlass.const_expr(self.cf)
            FLAT = cutlass.const_expr(self.FLAT)
            B = cutlass.const_expr(self._B)
            T = cutlass.const_expr(self._T)
            i = tidx
            while i < B * FLAT:
                b = i // FLAT
                rem = i % FLAT
                o = rem // CF
                c = rem % CF
                e = e0 + b
                eq = e if e < n_edge else n_edge - 1
                acc = cutlass.Float32(0.0)
                for ii in cutlass.range_constexpr(Dm):
                    acc += mKc[eq, o, ii] * rotated[b, ii * CF + c]
                mixed[b, rem] = acc * mCB[focus * CF + c]
                i += T
            cute.arch.sync_threads()

        @cute.jit
        def _gemm_fwd(self, hbuf, zbuf, s_w, mW, lyr, focus, tidx):
            """Compute ``zbuf = hbuf @ W[lyr, focus]`` (block-diagonal)."""
            T = cutlass.const_expr(self._T)
            RB = cutlass.const_expr(self._RB)
            RN = cutlass.const_expr(self._RN)
            B = cutlass.const_expr(self._B)
            for ob, sb in cutlass.const_expr(self._blocks):
                j = tidx
                while j < sb * sb:
                    s_w[(j // sb) * sb + (j % sb)] = mW[
                        lyr, focus, ob + (j // sb), ob + (j % sb)
                    ]
                    j += T
                cute.arch.sync_threads()
                n_mt = cutlass.const_expr((B // RB) * (sb // RN))
                racc = cute.make_rmem_tensor(
                    cute.make_layout((RB, RN)), cutlass.Float32
                )
                mt = tidx
                while mt < n_mt:
                    bi = (mt // (sb // RN)) * RB
                    nj = (mt % (sb // RN)) * RN
                    for r in cutlass.range_constexpr(RB):
                        for s in cutlass.range_constexpr(RN):
                            racc[r, s] = cutlass.Float32(0.0)
                    for k in cutlass.range(sb):
                        for r in cutlass.range_constexpr(RB):
                            a_rk = hbuf[bi + r, ob + k]
                            for s in cutlass.range_constexpr(RN):
                                racc[r, s] += a_rk * s_w[k * sb + nj + s]
                    for r in cutlass.range_constexpr(RB):
                        for s in cutlass.range_constexpr(RN):
                            zbuf[bi + r, ob + nj + s] = racc[r, s]
                    mt += T
                cute.arch.sync_threads()

        @cute.jit
        def _gate_projection(self, zbuf, s_w, mGW, lyr, focus, tidx):
            """Stage the gate matrix and its sigmoid outputs consecutively."""
            CF = cutlass.const_expr(self.cf)
            GO = cutlass.const_expr(self.gate_out)
            B = cutlass.const_expr(self._B)
            T = cutlass.const_expr(self._T)
            SIG_OFF = cutlass.const_expr(self.cf * self.gate_out)
            j = tidx
            while j < CF * GO:
                s_w[(j // GO) * GO + (j % GO)] = mGW[lyr, focus, j // GO, j % GO]
                j += T
            cute.arch.sync_threads()
            j = tidx
            while j < B * GO:
                b = j // GO
                o = j % GO
                acc = cutlass.Float32(0.0)
                for ii in cutlass.range_constexpr(CF):
                    acc += zbuf[b, ii] * s_w[ii * GO + o]
                s_w[SIG_OFF + b * GO + o] = cutlass.Float32(1.0) / (
                    cutlass.Float32(1.0) + cmath.exp(-acc)
                )
                j += T
            cute.arch.sync_threads()

        @cute.jit
        def _gated_fwd(self, zbuf, abuf, s_w, mGW, mExpand, lyr, focus, tidx):
            """Compute ``abuf = GatedActivation(zbuf)`` (silu l=0, gate l>0)."""
            CF = cutlass.const_expr(self.cf)
            GO = cutlass.const_expr(self.gate_out)
            Dm = cutlass.const_expr(self.Dm)
            B = cutlass.const_expr(self._B)
            T = cutlass.const_expr(self._T)
            SIG_OFF = cutlass.const_expr(self.cf * self.gate_out)
            self._gate_projection(zbuf, s_w, mGW, lyr, focus, tidx)
            j = tidx
            while j < B * CF:
                b = j // CF
                c = j % CF
                z = zbuf[b, c]
                abuf[b, c] = z / (cutlass.Float32(1.0) + cmath.exp(-z))
                j += T
            j = tidx
            while j < B * (Dm - 1) * CF:
                b = j // ((Dm - 1) * CF)
                rem = j % ((Dm - 1) * CF)
                d1 = rem // CF
                c = rem % CF
                lidx = mExpand[d1]
                abuf[b, (d1 + 1) * CF + c] = (
                    zbuf[b, (d1 + 1) * CF + c] * s_w[SIG_OFF + b * GO + lidx * CF + c]
                )
                j += T
            cute.arch.sync_threads()

        @cute.jit
        def _add_residual(self, state, update, tidx):
            """Accumulate a residual or its adjoint before reusing the tile."""
            FLAT = cutlass.const_expr(self.FLAT)
            B = cutlass.const_expr(self._B)
            T = cutlass.const_expr(self._T)
            i = tidx
            while i < B * FLAT:
                b = i // FLAT
                rem = i % FLAT
                state[b, rem] = state[b, rem] + update[b, rem]
                i += T
            cute.arch.sync_threads()

    class ValueRunner:
        """Hold one compiled program for a particular launch and weight layout."""

        def __init__(self, program: ValueProgram, weights: PackedWeights) -> None:
            self.op = program
            self.weights = weights
            self._compiled = None

        @staticmethod
        def _view(tensor: torch.Tensor) -> Any:
            return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(
                leading_dim=tensor.ndim - 1
            )

        def _run(
            self,
            x: torch.Tensor,
            src: torch.Tensor,
            d_to_m: torch.Tensor,
            kc: torch.Tensor,
            n_bucket: int,
            *operands: torch.Tensor,
        ) -> None:
            """Compile on first use and launch on the input device's current stream."""
            if not n_bucket:
                return
            validate_device_launch(self.op.cf, self.op.nf, self.op.tile, x.device)
            weights = self.weights
            if (
                x.dtype != torch.float32
                or d_to_m.dtype != torch.float32
                or kc.dtype != torch.float32
                or weights.so2_w.dtype != torch.float32
                or weights.gate_w.dtype != torch.float32
                or weights.channel_basis.dtype != torch.float32
            ):
                raise ValueError("CuTe SO(2) kernels require float32 tensors")
            expected_x = (self.op.D, self.op.nf * self.op.cf)
            if x.ndim != 3 or tuple(x.shape[1:]) != expected_x:
                raise ValueError(
                    f"expected x with trailing shape {expected_x}, got {tuple(x.shape)}"
                )
            if d_to_m.ndim != 3 or tuple(d_to_m.shape[1:]) != (self.op.Dm, self.op.D):
                raise ValueError(
                    f"expected d_to_m with trailing shape {(self.op.Dm, self.op.D)}, "
                    f"got {tuple(d_to_m.shape)}"
                )
            if kc.ndim != 3 or tuple(kc.shape[1:]) != (self.op.Dm, self.op.Dm):
                raise ValueError(
                    f"expected kc with trailing shape {(self.op.Dm, self.op.Dm)}, "
                    f"got {tuple(kc.shape)}"
                )
            args = (
                self._view(x),
                self._view(src.to(torch.int32)),
                self._view(d_to_m),
                self._view(kc),
                from_dlpack(weights.channel_basis, assumed_align=16),
                from_dlpack(weights.so2_w, assumed_align=16),
                from_dlpack(weights.gate_w, assumed_align=16),
                from_dlpack(weights.expand, assumed_align=16),
                *(self._view(tensor) for tensor in operands),
                cutlass.Int32(src.shape[0]),
                cutlass.Int32(n_bucket),
            )
            stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
            if self._compiled is None:
                self._compiled = cute.compile(self.op, *args, stream=stream)
            self._compiled(*args, stream=stream)
