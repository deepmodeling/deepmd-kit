// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Layout of the compact radial degree kernel of the SeZM convolutions.
//
// The m = 0 block owns (L + 1)^2 compact slots and the two signed
// m = 1 blocks share L^2 more. Each slot has one column per basis row.

#pragma once

namespace dpa4_sezm_kernels {

__host__ __device__ constexpr int compact_columns(int lmax, int rank) {
  return ((lmax + 1) * (lmax + 1) + lmax * lmax) * rank;
}

template <int L, int RANK>
struct CompactKernelIndex {
  __host__ __device__ static constexpr int columns() {
    return compact_columns(L, RANK);
  }
  __host__ __device__ static constexpr int column0(int i, int o) {
    return (i * (L + 1) + o) * RANK;
  }
  __host__ __device__ static constexpr int column1(int i, int o) {
    return ((L + 1) * (L + 1) + i * L + o) * RANK;
  }
};

// Contract one compact slot against the basis of one channel.
template <typename scalar_t, int RANK, typename acc_t>
__device__ __forceinline__ acc_t compact_entry_weight(const scalar_t* kb,
                                                      int column,
                                                      const acc_t* cbv) {
  acc_t weight = acc_t(0);
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    weight += (acc_t)kb[column + t] * cbv[t];
  }
  return weight;
}

// The RMS competition head consumes only output degree zero.
template <int L, int RANK, typename scalar_t, typename acc_t>
__device__ __forceinline__ acc_t
mix_order_zero(const acc_t* xl, const scalar_t* kb, const acc_t* cbv, int o) {
  constexpr int NS0 = L + 1;
  using Layout = CompactKernelIndex<L, RANK>;
  constexpr bool folded = RANK == 1;
  acc_t acc = acc_t(0);
#pragma unroll
  for (int i = 0; i < NS0; ++i) {
    const int column = Layout::column0(i, o);
    const acc_t weight =
        folded ? (acc_t)kb[column]
               : compact_entry_weight<scalar_t, RANK>(kb, column, cbv);
    acc += weight * xl[i];
  }
  if (folded) {
    acc *= cbv[0];
  }
  return acc;
}

// Degree mixing of one channel lane over the reduced rows of the m-major
// layout: row ``r`` of ``out`` receives the mixed row ``r``.
//
// The paired traversal adds cotangent contributions in accumulator precision.
// Forward activations round to the working type before either the resident
// tile or the focus-major tensor feeds the next projection.
//
// In rank one the basis is independent of the slot and factors out
// of the degree contraction.
template <bool ADD,
          typename scalar_t,
          int L,
          int RANK,
          typename acc_t,
          typename value_t>
__device__ __forceinline__ void degree_mix_rows(const acc_t* __restrict__ xl,
                                                const scalar_t* __restrict__ kb,
                                                const acc_t* __restrict__ cbv,
                                                value_t* __restrict__ out,
                                                int stride) {
  constexpr int NS0 = L + 1;
  using Layout = CompactKernelIndex<L, RANK>;
  constexpr bool folded = RANK == 1;
#pragma unroll
  for (int o = 0; o < NS0; ++o) {
    const acc_t acc = mix_order_zero<L, RANK>(xl, kb, cbv, o);
    if constexpr (ADD) {
      out[o * stride] += acc;
    } else {
      out[o * stride] = (scalar_t)acc;
    }
  }
#pragma unroll
  for (int o = 0; o < L; ++o) {
    acc_t an = acc_t(0);
    acc_t aq = acc_t(0);
#pragma unroll
    for (int i = 0; i < L; ++i) {
      const int column = Layout::column1(i, o);
      const acc_t weight =
          folded ? (acc_t)kb[column]
                 : compact_entry_weight<scalar_t, RANK>(kb, column, cbv);
      an += weight * xl[NS0 + i];
      aq += weight * xl[NS0 + L + i];
    }
    if (folded) {
      an *= cbv[0];
      aq *= cbv[0];
    }
    if constexpr (ADD) {
      out[(NS0 + o) * stride] += an;
      out[(NS0 + L + o) * stride] += aq;
    } else {
      out[(NS0 + o) * stride] = (scalar_t)an;
      out[(NS0 + L + o) * stride] = (scalar_t)aq;
    }
  }
}

// Store one rotated channel in the resident tile or focus-major tensor.
template <int L, int RANK, typename acc_t, typename scalar_t, typename value_t>
__device__ __forceinline__ void mix_lane(const acc_t* xl,
                                         const scalar_t* kc,
                                         const scalar_t* cb,
                                         int64_t edge,
                                         int c,
                                         int c_wide,
                                         value_t* ub,
                                         int cf) {
  constexpr int NS0 = L + 1;
  if constexpr (RANK == 0) {
    const scalar_t* rad = kc + edge * (int64_t)NS0 * c_wide + c;
#pragma unroll
    for (int o = 0; o < NS0; ++o) {
      ub[o * cf] = (scalar_t)(xl[o] * (acc_t)rad[o * (int64_t)c_wide]);
    }
#pragma unroll
    for (int o = 0; o < L; ++o) {
      const acc_t r = (acc_t)rad[(o + 1) * (int64_t)c_wide];
      ub[(NS0 + o) * cf] = (scalar_t)(xl[NS0 + o] * r);
      ub[(NS0 + L + o) * cf] = (scalar_t)(xl[NS0 + L + o] * r);
    }
  } else {
    acc_t cbv[RANK];
#pragma unroll
    for (int t = 0; t < RANK; ++t) {
      cbv[t] = (acc_t)cb[t * (int64_t)c_wide + c];
    }
    const scalar_t* kb = kc + edge * (int64_t)compact_columns(L, RANK);
    degree_mix_rows<false, scalar_t, L, RANK>(xl, kb, cbv, ub, cf);
  }
}

}  // namespace dpa4_sezm_kernels
