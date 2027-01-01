// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <deepmd/deepmd.hpp>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

#include "../support/expected_ref.h"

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

// The coordinates and type indices match the six-atom water references.
// Broadcast the same geometry to isolate changes of frame conditions.
template <int Frames = 1>
DP_Call water(int boundary) {
  static constexpr double xyz[] = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                   0.25,  3.32, 1.68, 3.36,  3.,   1.81,
                                   3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  static constexpr double box[][3] = {{13, 0, 0}, {0, 13, 0}, {0, 0, 13}};
  static constexpr int64_t types[] = {0, 1, 1, 0, 1, 1};
  static constexpr uint8_t pbc[][3] = {{0, 0, 0}, {1, 1, 1}};
  static constexpr int64_t shape[] = {Frames, 6, 3}, cell[] = {Frames, 3, 3};
  static constexpr int64_t strides[] = {0, 3, 1}, flags[] = {0, 1};
  static constexpr DP_View positions{
      xyz, {cpu, DP_FLOAT64, 3, shape, strides, sizeof xyz}};
  static constexpr DP_View lattice{
      box, {cpu, DP_FLOAT64, 3, cell, strides, sizeof box}};
  DP_Call call{};
  call.frames.positions = &positions;
  call.frames.atom_types = {
      types, {cpu, DP_INT64, 1, shape + 1, nullptr, sizeof types}};
  call.frames.cell = boundary == DP_PERIODIC ? &lattice : nullptr;
  call.frames.pbc = {pbc[boundary],
                     {cpu, DP_BOOL, 2, cell, flags, sizeof pbc[0]}};
  request_energy(call);
  return call;
}

// These six sites occupy a cubic 13 Å cell. The largest model cutoff,
// including virtual-site offsets, is less than half the cell width.
// Retain the nearest image of every distinct pair, including skin edges.
struct WaterNeighbors {
  int64_t offsets[7]{}, source[30]{}, images[30][3]{};
  const int64_t rows = 7, edges[2] = {30, 3};

  explicit WaterNeighbors(int boundary) {
    const auto* positions =
        static_cast<const double*>(water(boundary).frames.positions->data);
    int edge = 0;
    for (int i = 0; i < 6; ++i) {
      offsets[i] = edge;
      for (int j = 0; j < 6; ++j) {
        if (j == i) {
          continue;
        }
        source[edge] = j;
        if (boundary == DP_PERIODIC) {
          images[edge][0] =
              std::lround((positions[3 * i] - positions[3 * j]) / 13);
        }
        ++edge;
      }
    }
    offsets[6] = edge;
  }

  DP_Neighbors view() const {
    return {{offsets, {cpu, DP_INT64, 1, &rows, nullptr, sizeof offsets}},
            {source, {cpu, DP_INT64, 1, edges, nullptr, sizeof source}},
            {images, {cpu, DP_INT64, 2, edges, nullptr, sizeof images}},
            nullptr};
  }
};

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

inline void check_frames(const deepmd::Result& result,
                         const ExpectedRef& reference,
                         std::initializer_list<std::string> sections) {
  const auto count = static_cast<int64_t>(sections.size());
  check_shape(result.get_output("energy").values, {count});
  check_shape(result.get_output("atom_energy").values, {count, 6});
  check_shape(result.get_output("force").values, {count, 6, 3});
  check_shape(result.get_output("virial").values, {count, 3, 3});
  check_shape(result.get_output("atom_virial").values, {count, 6, 3, 3});
  size_t frame = 0;
  for (const auto& section : sections) {
    const auto energy = reference.get(section, "expected_e");
    const auto force = reference.get(section, "expected_f");
    const auto virial = reference.get(section, "expected_v");
    const double sum = std::accumulate(energy.begin(), energy.end(), 0.);
    double total[9]{};
    for (size_t i = 0; i < virial.size(); ++i) {
      total[i % 9] += virial[i];
    }
    const auto verify = [&](const char* name, const double* expected,
                            size_t n) {
      compare(name, values(result, name, n * sections.size()) + frame * n,
              expected, n);
    };
    verify("energy", &sum, 1);
    verify("atom_energy", energy.data(), energy.size());
    verify("force", force.data(), force.size());
    verify("virial", total, 9);
    verify("atom_virial", virial.data(), virial.size());
    ++frame;
  }
}

}  // namespace deepmd_test
