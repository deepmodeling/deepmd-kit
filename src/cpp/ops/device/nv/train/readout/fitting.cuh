// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/train/traversal/program.cuh"

namespace deepmd::training {

// Both heads share the affine output. The hidden layers use either SwiGLU
// with optional case modulation or a residual MLP with SiLU or tanh.
Var invariant_fitting(Program& p, Var descriptor, bool gated = false);

// Each scratch row concatenates the partial derivatives of the affine terms.
void reduce_channels(Run run, Index rows, Field first, Field second = {});

}  // namespace deepmd::training
