// SPDX-License-Identifier: LGPL-3.0-or-later
#include <stdexcept>

#include "ops/long_range/mesh_size.h"

int main() {
  using namespace deepmd::long_range;
  using Shape = std::array<int64_t, 3>;
  const auto fail = [](const std::string& message) {
    throw std::invalid_argument(message);
  };
  // Planning is independent of the memory available for an actual transform.
  const double narrow[] = {1048576, 0, 0, 0, 2, 0, 0, 0, 2};
  const double large[] = {2048, 0, 0, 0, 2048, 0, 0, 0, 2048};
  if (mesh_dimensions(narrow, 1, INT32_MAX, fail) != Shape{1048576, 2, 2} ||
      mesh_dimensions(large, 1, kSpectrumCapacity, fail) !=
          Shape{2048, 2048, 2048}) {
    return 1;
  }
  try {
    mesh_dimensions(large, 1, INT32_MAX, fail);
    return 2;
  } catch (const std::invalid_argument&) {
  }
  // The unrounded product fits. The smallest allowed FFT shape has 2^59
  // points, one more than a signed byte extent can hold in complex128.
  const double rounded[] = {524288, 0, 0, 0, 1048576, 0, 0, 0, 1048575};
  try {
    mesh_dimensions(rounded, 1, kSpectrumCapacity, fail);
    return 3;
  } catch (const std::invalid_argument&) {
  }
  // Each integer vector holds three int64 values. The same row of
  // 700001 cubed vectors is representable once but not twice.
  const Shape bounds{350000, 350000, 350000};
  if (!wave_table_fits(bounds, 1) || wave_table_fits(bounds, 2) ||
      wave_table_fits({INT64_MAX, 0, 0}, 1)) {
    return 4;
  }
  return 0;
}
