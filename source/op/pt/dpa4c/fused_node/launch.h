// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "../../fitting/fused_fitting.h"
#include "../graph_compress_launch.h"

namespace dpa4c_fs {

// Pass references to the frozen tensors in kernel argument space. A captured
// graph needs no additional device allocation for its per-layer pointers.
template <int Layers>
struct ModelParameters {
  const float* divisors = nullptr;
  const float *vector_probe = nullptr, *tensor_probe = nullptr;
  const float* gain = nullptr;
  const float* output_inv_std = nullptr;
  const float* alignment = nullptr;
  const float* mean = nullptr;
  const float* embedding = nullptr;
  float* paired_adjoint = nullptr;

  const float *unscaled_weight = nullptr, *unscaled_bias = nullptr;
  int width = 0, layers = 0, act = 0;
  const float* w[Layers] = {};
  const float* b[Layers] = {};
  const float* dt[Layers] = {};
  bool residual[Layers] = {};
  const float *w_head = nullptr, *b_head = nullptr;
  const double* atom_bias = nullptr;
  long ntypes = 0;
  const void* packed = nullptr;
  int* bad_force = nullptr;
  int coupling_count = 0;
  const int *coupling_meta = nullptr, *coupling_entry = nullptr;
  const float* coupling_value = nullptr;
  int products = 0;
};

// The node count is padded to pointer alignment before the five pointers.
constexpr int kMaxLayers =
    deepmd::fitting_layer_capacity<ModelParameters, 6 * sizeof(void*)>();
using ModelParams = ModelParameters<kMaxLayers>;

}  // namespace dpa4c_fs

namespace dpa4c_fused_node {
using dpa4c_fs::kMaxLayers;
struct Launch : dpa4c_fs::ModelParams {
  explicit Launch(const deepmd_dpa4c::Arguments& a)
      : n(a.node_count), atype(a.atype + a.node_begin), state(a.state_out) {
    divisors = a.descriptor;
    alignment = a.readout_matrices;
    output_inv_std = a.output_inv_std;
    mean = a.output_mean;
    embedding = a.type_embedding;
    coupling_count = a.coupling_count;
    coupling_meta = a.coupling_meta;
    coupling_entry = a.coupling_entry;
    coupling_value = a.coupling_value;
  }
  int n;
  const long* atype;
  const float* state;
  int sms = 0;
  double* atom_energy = nullptr;
  float* dmom = nullptr;
  const double* seed = nullptr;
};

struct Tile {
  void (*kernel)(int,
                 const long*,
                 const float*,
                 dpa4c_fs::ModelParams,
                 double*,
                 float*,
                 const double*) = nullptr;
  int rows = 0;
  int threads = 0;
  int resident = 0;
  size_t bytes = 0;
};

struct TileSet {
  Tile single, paired;
};

struct LaunchPlan {
  TileSet standard, uniform;
};

bool fits(int channels,
          int lmax,
          int width,
          int layers,
          int products,
          int act,
          const cudaDeviceProp& device,
          LaunchPlan& plan);
cudaError_t launch(const Launch& a,
                   const LaunchPlan& plan,
                   cudaStream_t stream);
}  // namespace dpa4c_fused_node
