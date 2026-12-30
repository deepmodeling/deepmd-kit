// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "readout.h"

namespace deepmd::long_range {

struct ChargeInteraction {
  const at::Tensor& total_charge;
  const at::Tensor& coefficient;
  std::int64_t kernel, channel, order;
  double spacing, prefactor;
};

// The operator supplies one hidden matrix per layer and may append the
// packed transpose. An evaluation consumes this pack and lends the tile
// callbacks to the descriptor through the last gradient accumulation.
struct ChargeHead {
  std::vector<at::Tensor> ws, bs;
  std::vector<std::int64_t> resnets;
  at::Tensor w_head, b_head, bias;
  std::int64_t act;

  void evaluate(const FrameInputs& frame,
                DescriptorLayout layout,
                const ChargeInteraction& interaction,
                InteractionTerms& terms,
                std::optional<std::vector<std::int64_t>> routes,
                const std::function<void(const FeatureReadout&)>& apply);
};

}  // namespace deepmd::long_range
