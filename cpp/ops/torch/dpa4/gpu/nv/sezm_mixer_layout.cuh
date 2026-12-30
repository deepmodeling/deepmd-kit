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

#ifdef TORCH_CHECK
// Validate the compact degree kernel width and packed channel-basis rows
// against the shared layout formulas.
inline void check_mixer_layout(int64_t n_edge,
                               int64_t c_wide,
                               const at::Tensor& kc,
                               const at::Tensor& cb,
                               int64_t lmax,
                               int64_t rank,
                               const char* who) {
  TORCH_CHECK(c_wide > 0, who, ": channel width must be positive");
  if (rank == 0) {
    TORCH_CHECK(kc.numel() == n_edge * (lmax + 1) * c_wide, who,
                ": a mixer-free block expects one radial row per degree");
    return;
  }
  TORCH_CHECK(cb.numel() == rank * c_wide, who,
              ": the channel basis must carry one row per rank component");
  const int64_t columns = compact_columns((int)lmax, (int)rank);
  TORCH_CHECK(kc.numel() == n_edge * columns, who,
              ": the compact degree kernel must carry ", columns,
              " columns per edge");
}
#endif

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

// Degree mixing of one channel lane over the reduced rows of the m-major
// layout: row ``r`` of ``out`` receives the mixed row ``r``.
//
// ``ADD`` selects accumulation onto the target (the paired forward's two output
// surfaces) over assignment (the single-output kernels); ``stride`` places the
// rows, which is the focus stride of a focus-major surface and one for a
// compact row array.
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
    if constexpr (ADD) {
      out[o * stride] += acc;
    } else {
      out[o * stride] = (value_t)acc;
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
      out[(NS0 + o) * stride] = (value_t)an;
      out[(NS0 + L + o) * stride] = (value_t)aq;
    }
  }
}

}  // namespace dpa4_sezm_kernels
