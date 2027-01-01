// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

namespace deepmd::runtime {

struct AtomSlots {
  at::Tensor types;
  bool may_have_padding;
  at::Tensor mask;

  // A recorded runner masks coordinates inside the graph. Only explicit
  // condition and frame-size checks need a mask before replay.
  const at::Tensor& padding() {
    if (!mask.defined()) {
      mask = types.eq(-1);
    }
    return mask;
  }

  // Select zeros before validation or arithmetic. An unused row may contain
  // non-finite values, and the caller's storage is read-only.
  at::Tensor clear_padding(const at::Tensor& values) {
    return may_have_padding ? values.masked_fill(padding().unsqueeze(-1), 0)
                            : values;
  }
};

}  // namespace deepmd::runtime
