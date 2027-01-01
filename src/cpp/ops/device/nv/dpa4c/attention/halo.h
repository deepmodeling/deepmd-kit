// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include "exchange/border_exchange.h"

namespace deepmd {

/// Validated local image mapping for the further descriptor blocks.
struct HaloPlan {
  at::Tensor send_nodes;
  at::Tensor swaps;
  long owned;

  void exchange(const at::Tensor& rows) const {
    if (swaps.defined()) {
      deepmd::border_exchange(rows, send_nodes, swaps);
    }
  }
};

}  // namespace deepmd
