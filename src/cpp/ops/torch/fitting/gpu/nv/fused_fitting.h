// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace deepmd {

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
  int din;
  int din_stride;
  int n_layer;
};

// The two-layer gated network reads either an independent input and
// output or one descriptor in place. A tiled forward needs two value/gate
// sheets with 4 * nodes * width floats in total. A null d_x omits the
// pullback, so no seed or packed transpose is needed.
cudaError_t launch_swiglu(cudaStream_t stream,
                          const FusedNetwork& p,
                          int width,
                          std::int64_t route);

}  // namespace deepmd
