// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "program.cuh"

namespace deepmd::training {

enum class Activation { SiLU, SwiGLU, Tanh };

// The feature and case columns of the first projection share one matrix.
// A single task offset supplies every physical and isolated reference row.
void fold_case_embedding(
    Program& p, int features, Var code, Var& weight, Var& bias);
Var invariant_fitting(Program& p, Var descriptor);

// Each scratch row concatenates the partial derivatives of the affine terms.
void reduce_channels(Run run, Index rows, Field first, Field second = {});
Var fitting_activation(Program& p,
                       Var projection,
                       Var bias,
                       Activation activation,
                       Var residual = nullptr);

}  // namespace deepmd::training
