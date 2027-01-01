// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace deepmd {

/// Columns of a row of the swap table of a border plan.
enum BorderSwapColumn : int {
  kBorderSendRank = 0,
  kBorderReceiveRank = 1,
  kBorderSendCount = 2,
  kBorderReceiveCount = 3,
  kBorderFirstReceive = 4,
  kBorderSwapColumns = 5,
};

/// Result of collective activation, encoded as an int64 Torch operator result.
/// Cold NCCL connections need an eager exchange before graph capture.
enum class BorderActivation : std::int64_t { Mpi = 0, Cold = 1, Warm = 2 };

}  // namespace deepmd
