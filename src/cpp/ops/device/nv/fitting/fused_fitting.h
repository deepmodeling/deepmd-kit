// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

/// Maximum layer count of a fused launch.
constexpr int kFusedLayers = 8;

/// The energy head indexes one bias per element in the network type map.
struct FittingBias {
  const double* values;
  long ntypes;
};

/// A launch borrows all storage. Ordinary layers project to one column
/// per channel. SwiGLU layers project to a value and a gate per channel.
struct FusedNetwork {
  const float* x;                 //!< (nodes, din) network input.
  const long* atype;              //!< (nodes,) atom types.
  const float* w[kFusedLayers];   //!< (din_l, columns) weights.
  const float* wt[kFusedLayers];  //!< (columns, pitch_l) transposed weights.
  int pitch[kFusedLayers];        //!< Row pitch of wt, din_l rounded to 4.
  const float* b[kFusedLayers];   //!< (columns,) biases or nullptr.
  int residual[kFusedLayers];     //!< Identity residual of each layer.
  const float* w_head;            //!< (width,) head weight.
  const float* b_head;            //!< (1,) head bias or nullptr.
  FittingBias bias_atom_e;
  const double* d_e;  //!< (nodes,) energy cotangent or nullptr.
  float* saved;       //!< Saved projections and exchange workspace.
  double* e;          //!< (nodes,) atomic energy.
  float* d_x;         //!< (nodes, din) input cotangent, possibly
                      //!< in place of x, or nullptr for forward.
  long nodes;
  int din;
  int din_stride;
  int n_layer;
};

}  // namespace deepmd
