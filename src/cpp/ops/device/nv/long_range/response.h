// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/ops/from_blob.h>

namespace deepmd::long_range {

// A zero-row domain can supply a null pointer. Its device is determined
// by the caller's workspace, never inferred from the borrowed address.
inline at::Tensor workspace_view(void* data,
                                 at::IntArrayRef size,
                                 const at::TensorOptions& options) {
  return at::for_blob(data, size)
      .options(options)
      .target_device(options.device())
      .make_tensor();
}

inline double* output_data(const at::Tensor& output) {
  return output.defined() ? output.data_ptr<double>() : nullptr;
}

// The total strain derivative is reduced before rounding the atomic
// shares. Its value is independent of the requested atomic outputs.
struct InteractionTerms {
  at::Tensor atom_energy, force, atom_virial, frame_virial;
};

// The explicit terms enter the epilogue. The derivative with respect to the
// projected sources feeds the descriptor pullback when forces are requested.
struct FieldResponse {
  InteractionTerms terms;
  at::Tensor derivative;
};

}  // namespace deepmd::long_range
