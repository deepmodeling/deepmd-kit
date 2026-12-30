// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace deepmd {

// CUDA's portable by-value argument limit is 4 KiB. Larger records
// require a CUDA 12.1 toolchain and driver support. Use the actual padded
// struct size, accounting for arguments outside the layer table.
template <template <int> class Record,
          int Extra,
          int Low = 0,
          int High = 4096 / sizeof(void*)>
constexpr int fitting_layer_capacity() {
  constexpr int mid = (Low + High + 1) / 2;
  if constexpr (Low == High) {
    return Low;
  } else if constexpr (sizeof(Record<mid>) + Extra <= 4096) {
    return fitting_layer_capacity<Record, Extra, mid, High>();
  } else {
    return fitting_layer_capacity<Record, Extra, Low, mid - 1>();
  }
}

/// Hidden layers the fused kernel carries.
constexpr int kFusedLayers = 8;

struct FusedNetwork {
  const float* x;                 //!< (nodes, din) network input.
  const long* atype;              //!< (nodes,) atom types.
  const float* w[kFusedLayers];   //!< (din_l, width) weights.
  const float* wt[kFusedLayers];  //!< (width, pitch_l) transposed weights.
  int pitch[kFusedLayers];        //!< Row pitch of wt, din_l rounded to 4.
  const float* b[kFusedLayers];   //!< (width,) biases or nullptr.
  int residual[kFusedLayers];     //!< Identity residual of each layer.
  const float* w_head;            //!< (width,) head weight.
  const float* b_head;            //!< (1,) head bias or nullptr.
  const double* bias_atom_e;      //!< (ntypes,) per-type energy bias.
  const double* d_e;              //!< (nodes,) energy cotangent or nullptr.
  float* saved;                   //!< n_layer sheets of (nodes, width): the
                                  //!< pre-activations of every layer but the
                                  //!< last, then the exchange sheet.
  double* e;                      //!< (nodes,) atomic energy.
  float* d_x;                     //!< (nodes, din) input cotangent, possibly
                                  //!< in place of x, or nullptr for forward.
  long nodes;
  long ntypes;
  int din;
  int din_stride;
  int n_layer;
};

// A gated network reads either an independent input and output or one
// descriptor in place. A tiled forward needs one value/gate sheet per
// layer, each holding 2 * nodes * width floats. A null d_x omits the
// pullback, so no seed or packed transpose is needed.
cudaError_t launch_swiglu(cudaStream_t stream,
                          const FusedNetwork& p,
                          int width,
                          std::int64_t route);

}  // namespace deepmd
