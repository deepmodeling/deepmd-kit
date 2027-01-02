// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "tabulation/spline.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace deepmd::spline {

// Each point maps to a vector of quintic spline values. For y = f(x), the
// backward pass evaluates Jᵀ dy. Differentiating it with respect to dy in
// direction v gives J v, which only uses the first derivative of f.
enum class Pass { Value, Pullback, Directional };

// The table stores six coefficients per column in ascending powers of the
// displacement from the interval's left knot. The layout is computed on the
// host. All pointers refer to contiguous storage on the selected device.
template <Grid grid, typename T>
struct Lookup {
  Layout<grid, T> layout;
  const T* table;
  const T* x;
  std::int64_t count;
  int width;
  // The vector buffer holds y, dy or J v. The scalar buffer holds Jᵀ dy
  // or v and is unused for the value pass.
  T* vectors;
  T* scalars;
};

template <Grid grid, typename T>
void evaluate_cpu(Pass pass, const Lookup<grid, T>& lookup);

#ifdef DEEPMD_TORCH_HAS_CUDA
template <Grid grid, typename T>
void evaluate_cuda(Pass pass,
                   const Lookup<grid, T>& lookup,
                   cudaStream_t stream);
#endif

}  // namespace deepmd::spline
