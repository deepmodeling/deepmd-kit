// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include "readout_widths.h"

namespace deepmd_dpa4c {
// Frozen parameters are concatenated in this order. The final vector
// probe may be omitted when it is the identity.
struct ReadoutLayout {
  long rows, hidden, types;
  int c1, c2;

  long bias() const { return rows * hidden; }
  long gain() const { return bias() + types * hidden; }
  long tensor() const { return gain() + rows; }
  long vector() const { return tensor() + c2 * 2; }
  long size() const { return vector() + c1 * c2; }

  torch::Tensor weight(const torch::Tensor& params) const {
    return params.narrow(0, 0, bias()).view({rows, hidden});
  }
};

torch::Tensor fold_readout(const torch::Tensor& matrices,
                           const torch::Tensor& mean,
                           const torch::Tensor& inv_std,
                           const torch::Tensor& embedding,
                           const torch::Tensor& first,
                           const torch::Tensor& bias);
}  // namespace deepmd_dpa4c
