// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/train/traversal/program.cuh"

namespace deepmd::training::radial_mlp {

// Smallest power-of-two warp subgroup spanning the channel axis.
__host__ __device__ constexpr int channel_group(int channels) {
  return channels <= 4 ? 4 : channels <= 8 ? 8 : channels <= 16 ? 16 : 32;
}

// A scalar input expands into Gaussian basis functions followed by two
// bias-free SwiGLU layers and a linear output projection.
struct Branch {
  Var input, up, hidden, output;
  const float* centers;
  float coeff;

  int width() const { return output->width; }
  int neurons() const { return hidden->rows; }
  void validate(int channels) const;
};

// Each tile binds a range of scalar inputs to its output planes. Forward
// writes values and optional unit slopes. Reverse reads their adjoints.
struct Tile {
  const Branch* branch;
  const float* input;
  float *value, *slope;
  double *up_grad, *hidden_grad, *output_grad;
};

bool can_fuse(const Branch* branches, int count);
Var factorized(Program& p, Branch w);

// The optional device count bounds a tile of packed scalar inputs in the
// tangent and joint pullback passes. Each batch uses one slope convention.
void evaluate(
    Run run, const Tile* tiles, int count, Index rows, const int* pair_count);

}  // namespace deepmd::training::radial_mlp
