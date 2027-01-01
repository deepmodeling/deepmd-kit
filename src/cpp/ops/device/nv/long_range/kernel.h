// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/Exception.h>

#include <cstdint>

namespace deepmd::long_range {

enum KernelKind : int { kLes = 0, kSog = 1 };

// A sum of Gaussians stores all amplitudes followed by all rates. The
// device kernels stage at most kMaxGaussians pairs in shared memory.
constexpr int kMaxGaussians = 32;

inline int validate_kernel(std::int64_t kernel, std::int64_t coefficients) {
  if (kernel == kLes) {
    TORCH_CHECK(coefficients == 1,
                "Expected one coefficient for the erf kernel, got ",
                coefficients);
    return 0;
  }
  TORCH_CHECK(kernel == kSog, "Unknown long-range kernel ", kernel);
  TORCH_CHECK(coefficients > 0 && coefficients % 2 == 0 &&
                  coefficients <= 2 * kMaxGaussians,
              "Expected two coefficients per Gaussian for 1 to ", kMaxGaussians,
              " Gaussians, got ", coefficients, " coefficients");
  return static_cast<int>(coefficients / 2);
}

}  // namespace deepmd::long_range
