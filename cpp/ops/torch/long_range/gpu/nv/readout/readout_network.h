// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd::long_range::readout {

// Non-owning FP32 view of a row-major (in, out) matrix. The bias and
// per-channel timestep are optional. For a GLU, out counts both halves.
struct Layer {
  const float *w, *b, *dt;
  int in, out;
};

}  // namespace deepmd::long_range::readout
