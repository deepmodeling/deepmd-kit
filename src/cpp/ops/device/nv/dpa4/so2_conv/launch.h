// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Launch policy and per-shape entry points of the fused DPA4 / SeZM SO(2)
// convolution.
//
// The kernels are templated on the spherical-harmonic degree and the focus
// width because both size register-resident state. Every other configuration
// dimension except the single attention head is a runtime argument.
//
// Each direction and shape in ``shapes.def`` has its own translation
// unit so the expensive template instantiations can compile in parallel.

#pragma once

#include <cuda_runtime.h>

#include "device/nv/dispatch/device_profile.h"
#include "so2_conv.cuh"

namespace dpa4 {

/// A panel stages PK reduction rows. Increasing its depth amortizes
/// synchronization at the cost of PK * NMAX floats per buffer.
constexpr int panel_depth_of(int nmax) {
  if (nmax <= 64) {
    return 32;
  }
  if (nmax <= 128) {
    return 16;
  }
  if (nmax <= 384) {
    return 8;
  }
  return 4;
}

// The defaults target RTX PRO 6000 Blackwell and H20. A thread keeps
// TM * RB activation values in registers. Larger TM reuses more weights,
// while higher OCC limits the registers available per thread.
// Set DPA4_TILE_TM, DPA4_TILE_WARPS, DPA4_TILE_PK or DPA4_TILE_OCC as
// compiler definitions. Validate the selected tile in the full model graph.
#ifndef DPA4_TILE_TM
#define DPA4_TILE_TM 0
#endif
#ifndef DPA4_TILE_WARPS
#define DPA4_TILE_WARPS 0
#endif
#ifndef DPA4_TILE_PK
#define DPA4_TILE_PK 0
#endif
#ifndef DPA4_TILE_OCC
#define DPA4_TILE_OCC 0
#endif

template <int L, int CF>
struct ConvLaunch {
  static constexpr int RB = ConvShape<L, CF>::RB;
  static constexpr int NMAX = ConvShape<L, CF>::NMAX;
  static constexpr int TM = DPA4_TILE_TM ? DPA4_TILE_TM : ((RB <= 26) ? 4 : 2);
  static constexpr int WARPS = DPA4_TILE_WARPS ? DPA4_TILE_WARPS : 4;
  static constexpr int PK = DPA4_TILE_PK ? DPA4_TILE_PK : panel_depth_of(NMAX);
  static constexpr int OCC =
      DPA4_TILE_OCC ? DPA4_TILE_OCC
                    : ((RB <= 8) ? 4 : ((RB <= 14) ? 3 : ((RB <= 26) ? 2 : 3)));
  using Tile = ConvTile<TM, WARPS, PK, OCC>;
};

/// Narrow parity blocks amortize their weight panels over eight warps.
/// The basis-free mixer uses a shallower panel to stage more radial values.
/// Binding and execution share the tile selection and memory footprint.
template <int L, int CF, bool Backward, typename Visit>
auto with_conv_tile(const ConvArgs& args, Visit visit) {
  const auto bytes = [&](auto tile) {
    return ConvSmem<L, CF, decltype(tile)>::bytes(args.kc_len, Backward,
                                                  args.parity);
  };
  if constexpr (L <= 2 && CF == 32 && !DPA4_TILE_TM && !DPA4_TILE_WARPS &&
                !DPA4_TILE_PK && !DPA4_TILE_OCC) {
    if (args.parity) {
      const int limit = deepmd::current_device_caps().max_smem_optin;
      if (args.rank == 0) {
        using T = ConvTile<4, 8, 16, 2>;
        if (bytes(T{}) + sizeof(ConvEdgeIndices<T>) <= limit) {
          return visit(T{}, bytes(T{}));
        }
      } else {
        using T = ConvTile<4, 8, 32, 2>;
        if (bytes(T{}) + sizeof(ConvEdgeIndices<T>) <= limit) {
          return visit(T{}, bytes(T{}));
        }
      }
    }
  }
  using T = typename ConvLaunch<L, CF>::Tile;
  return visit(T{}, bytes(T{}));
}

/// Launch one forward evaluation. Defined by the ``(L, CF)`` translation unit.
template <int L, int CF>
void conv_forward_launch(const ConvArgs& args,
                         int n_node,
                         float* out,
                         float* pre_gate,
                         cudaStream_t stream);

/// Launch one backward evaluation. Defined by the ``(L, CF)`` translation unit.
template <int L, int CF>
void conv_backward_launch(const ConvArgs& args,
                          int n_node,
                          const float* g_out,
                          const float* w0t,
                          const float* w1t,
                          const float* gwt,
                          float* g_x,
                          float* g_runs,
                          float* g_kc,
                          float* g_alpha,
                          cudaStream_t stream);

#define DPA4_CONV(LV, CFV)                                            \
  extern template void conv_forward_launch<LV, CFV>(                  \
      const ConvArgs&, int, float*, float*, cudaStream_t);            \
  extern template void conv_backward_launch<LV, CFV>(                 \
      const ConvArgs&, int, const float*, const float*, const float*, \
      const float*, float*, float*, float*, float*, cudaStream_t);

#include "shapes.def"

#undef DPA4_CONV

}  // namespace dpa4
