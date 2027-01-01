// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <deepmd/deepmd.hpp>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>

namespace deepmd_test {

inline constexpr DP_Device cpu{DP_CPU, 0};

inline void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Operation>
void reject(DP_Status expected, Operation operation) {
  try {
    operation();
  } catch (const deepmd::Error& error) {
    if (error.status != expected) {
      throw;
    }
    return;
  }
  throw std::runtime_error("Unexpected success");
}

inline const DP_EntryInfo& entry(const deepmd::Program& program,
                                 int boundary,
                                 int layout = DP_PADDED) {
  const auto& info = program.describe();
  for (uint64_t i = 0; i < info.entry_count; ++i) {
    const auto& item = info.entries[i];
    if (item.device_kind == DP_CPU && item.boundary == boundary &&
        item.layout == layout) {
      return item;
    }
  }
  throw std::runtime_error("Missing CPU deployment entry");
}

inline void request_energy(DP_Call& call, bool magnetic = false) {
  static constexpr DP_OutputRequest outputs[] = {
      {"atom_energy", nullptr, nullptr}, {"force", nullptr, nullptr},
      {"energy", nullptr, nullptr},      {"virial", nullptr, nullptr},
      {"atom_virial", nullptr, nullptr}, {"force_mag", nullptr, nullptr}};
  call.outputs = outputs;
  call.output_count = magnetic ? std::size(outputs) : std::size(outputs) - 1;
}

inline const double* values(const deepmd::Result& result,
                            const char* name,
                            size_t count) {
  const auto view = result.get_output(name).values;
  const auto& layout = view.layout;
  check(layout.dtype == DP_FLOAT64 && !layout.strides &&
            layout.accessible_bytes >= count * sizeof(double) &&
            std::accumulate(layout.shape, layout.shape + layout.rank, size_t{1},
                            std::multiplies<>()) == count,
        std::string("Unexpected layout for ") + name);
  return static_cast<const double*>(view.data);
}

inline void check_shape(const DP_View& view,
                        std::initializer_list<int64_t> shape) {
  check(view.layout.rank == shape.size() &&
            std::equal(shape.begin(), shape.end(), view.layout.shape),
        "Unexpected tensor shape");
}

inline void compare(const char* name,
                    const double* actual,
                    const double* expected,
                    size_t count,
                    double tolerance = 1e-10) {
  for (size_t i = 0; i < count; ++i) {
    if (!(std::abs(actual[i] - expected[i]) <= tolerance)) {
      std::cerr.precision(17);
      std::cerr << name << '[' << i << "] expected " << expected[i] << ", got "
                << actual[i] << '\n';
      throw std::runtime_error("Inconsistent prediction");
    }
  }
}

}  // namespace deepmd_test
