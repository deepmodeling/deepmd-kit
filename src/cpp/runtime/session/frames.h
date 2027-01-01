// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include "runtime/validation/layout.h"

struct DP_Session;

namespace deepmd::runtime {

struct Arrays {
  c10::Device device;
  std::vector<Span> spans;

  at::Tensor read(const DP_View& input, const char* name, bool host = false);

  at::Tensor write(const DP_Buffer* buffer,
                   const char* name,
                   int32_t dtype,
                   at::IntArrayRef shape);
};

// A generated program receives equal-width frames. Packed inputs only acquire
// padding inside the call. row_map maps each original row into that layout,
// including the indices used by external candidates.
struct Batch {
  int64_t frames;
  int64_t atoms;
  at::Tensor boundaries;
  at::Tensor row_map;

  int64_t begin(int64_t frame) const;

  Batch(Arrays& arrays, const DP_View* offsets, const at::Tensor& positions);

  at::Tensor padded(const at::Tensor& value, int64_t fill) const;

  at::Tensor original_rows(const at::Tensor& padded, int64_t axis) const;

  std::vector<int64_t> shape(const DP_Quantity& quantity) const;
};

struct Inputs {
  Batch batch;
  std::vector<at::Tensor> arguments;

  Inputs(Arrays& arrays,
         const DP_Session& session,
         const DP_Call& call,
         at::Tensor positions);
};

}  // namespace deepmd::runtime
