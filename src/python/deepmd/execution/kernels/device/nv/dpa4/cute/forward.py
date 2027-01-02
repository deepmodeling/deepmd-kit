# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN201, ANN204
"""
CuTe-DSL fused forward kernel for the SeZM SO(2) value path.

One bucketed kernel folds the entire per-edge value path of ``SO2Convolution``
into a single launch::

    gather x[src] -> rotate_to_local (D_to_m)                 [prologue, in smem]
      -> radial degree mix (Kc, channel_basis)                [prologue, in smem]
      -> 2x (block-diagonal SO2Linear + GatedActivation + residual)   [in smem]
      -> block-diagonal SO2Linear + residual                    [in smem]
      -> x_local (E, F, D_m, Cf)                              [+ pre-mixing l=0 scalar]

The block-diagonal ``SO2Linear`` weight is staged in shared memory once per
bucket and reused across the bucket's ``B`` edges (register-blocked ``RB x RN``
FMA micro-tile), so the ``E x D_m x C`` intermediates of all three mixing layers
stay resident on chip and never reach DRAM. The focus competition (a per-edge
softmax of the pre-mixing ``l = 0`` feature) is applied outside the kernel from
the returned ``focus_gate`` scalar.

Grid ``(n_bucket, n_focus)``; one CTA owns ``B`` edges of one focus stream.
All accumulation is fp32 IEEE (no TF32) to keep the potential-energy surface
smooth.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.execution.kernels.device.nv.dpa4.cute.program import (
    N_GATED,
    SEZM_CUTE_AVAILABLE,
)

if TYPE_CHECKING:
    import torch

if SEZM_CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda  # noqa: TC002 - CuTe resolves stream annotations.
    import cutlass
    import cutlass.cute as cute

    from deepmd.execution.kernels.device.nv.dpa4.cute.program import (
        FORWARD_TILE,
        PackedWeights,
        ValueProgram,
        ValueRunner,
    )

    class ForwardProgram(ValueProgram):
        """Fused forward program for one edge bucket and one focus stream."""

        @cute.jit
        def __call__(
            self,
            mX,
            mSrc,
            mDtoM,
            mKc,
            mCB,
            mW,
            mGW,
            mExpand,
            mOut,
            mFocusGate,
            n_edge: cutlass.Int32,
            n_bucket: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                mX, mSrc, mDtoM, mKc, mCB, mW, mGW, mExpand, mOut, mFocusGate, n_edge
            ).launch(grid=[n_bucket, self.nf, 1], block=[self._T, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            mX,
            mSrc,
            mDtoM,
            mKc,
            mCB,
            mW,
            mGW,
            mExpand,
            mOut,
            mFocusGate,
            n_edge: cutlass.Int32,
        ):
            CF = cutlass.const_expr(self.cf)
            FLAT = cutlass.const_expr(self.FLAT)
            B = cutlass.const_expr(self._B)
            T = cutlass.const_expr(self._T)
            SCR = cutlass.const_expr(self._scr)

            tidx, _, _ = cute.arch.thread_idx()
            bucket, focus, _ = cute.arch.block_idx()
            e0 = bucket * B

            smem = cutlass.utils.SmemAllocator()
            s_cur = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((B, FLAT), stride=(FLAT, 1)), 16
            )
            s_tmp = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((B, FLAT), stride=(FLAT, 1)), 16
            )
            s_scr = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((SCR,), stride=(1,)), 16
            )

            # === Step 1. Rotate and mix radial degrees ===
            self._rotate(mX, mSrc, mDtoM, s_tmp, n_edge, e0, focus, tidx)
            self._mix(s_tmp, mKc, mCB, s_cur, n_edge, e0, focus, tidx)

            # === Step 2. Emit the pre-mixing l=0 scalar for the focus competition ===
            i = tidx
            while i < B * CF:
                b = i // CF
                c = i % CF
                mFocusGate[e0 + b, focus, c] = s_cur[b, c]
                i += T
            cute.arch.sync_threads()

            # === Step 3. Apply two gated residual layers and a linear residual ===
            for lyr in cutlass.range_constexpr(N_GATED + 1):
                self._gemm_fwd(s_cur, s_tmp, s_scr, mW, lyr, focus, tidx)
                if lyr < N_GATED:
                    self._gated_fwd(s_tmp, s_tmp, s_scr, mGW, mExpand, lyr, focus, tidx)
                self._add_residual(s_cur, s_tmp, tidx)

            # === Step 4. Write the pre-focus-compete local features (E, F, D_m, Cf) ===
            i = tidx
            while i < B * FLAT:
                b = i // FLAT
                rem = i % FLAT
                o = rem // CF
                c = rem % CF
                mOut[e0 + b, focus, o, c] = s_cur[b, rem]
                i += T

    class ForwardRunner(ValueRunner):
        """Launch the forward program with a dedicated tile configuration."""

        def __init__(
            self,
            weights: PackedWeights,
            cf: int,
            n_focus: int,
            *,
            bucket: int = FORWARD_TILE.bucket,
            threads: int = FORWARD_TILE.threads,
            rb: int = FORWARD_TILE.rb,
            rn: int = FORWARD_TILE.rn,
        ) -> None:
            program = ForwardProgram(
                cf,
                n_focus,
                bucket=bucket,
                threads=threads,
                rb=rb,
                rn=rn,
                state_buffers=FORWARD_TILE.state_buffers,
                gate_buffers=FORWARD_TILE.gate_buffers,
            )
            super().__init__(program, weights)

        def __call__(
            self,
            x: torch.Tensor,
            src: torch.Tensor,
            d_to_m: torch.Tensor,
            kc: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run the fused forward.

            Parameters
            ----------
            x : torch.Tensor
                Node features with shape (N, D, C_wide).
            src : torch.Tensor
                Per-edge source-node indices with shape (E,).
            d_to_m : torch.Tensor
                Row-projected Wigner-D with shape (E, D_m, D).
            kc : torch.Tensor
                Radial degree kernel with shape (E, D_m, D_m).

            Returns
            -------
            x_local : torch.Tensor
                Pre-focus-compete local features with shape (E, F, D_m, Cf).
            focus_gate : torch.Tensor
                Pre-mixing l=0 scalar with shape (E, F, Cf).
            """
            n_edge = src.shape[0]
            bucket = self.op._B
            n_bucket = (n_edge + bucket - 1) // bucket
            n_pad = n_bucket * bucket
            out = x.new_empty(n_pad, self.op.nf, self.op.Dm, self.op.cf)
            fgate = x.new_empty(n_pad, self.op.nf, self.op.cf)
            self._run(x, src, d_to_m, kc, n_bucket, out, fgate)
            return out[:n_edge], fgate[:n_edge]
