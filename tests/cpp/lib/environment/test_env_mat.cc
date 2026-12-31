// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "components.h"
#include "env_mat.h"
#include "errors.h"
#include "neighbor_rows.h"
#include "periodic_environment.h"
#include "prod_env_mat.h"
#include "switcher.h"

namespace {

using deepmd_test::BatchedNeighborRows;
using deepmd_test::expect_components;
using deepmd_test::image_neighbors;
using deepmd_test::repeat_vector;
using deepmd_test::two_cells;

constexpr int kCenters = 6;
constexpr int kAtoms = 48;
constexpr float kCutoff = 6.f;
constexpr float kSmooth = 0.8f;

// Five physical neighbors in distance order. The first component of each
// angular row is the radial channel. Typed slots use two groups of ten.
constexpr double kValues[kCenters][5][4] = {
    {
        {1.02167, -0.77271, 0.32370, 0.58475},
        {0.99745, 0.41810, 0.75655, -0.49773},
        {0.12206, 0.12047, 0.01502, -0.01263},
        {0.10564, 0.10495, -0.00143, 0.01198},
        {0.03103, 0.03041, 0.00452, -0.00425},
    },
    {
        {1.02167, 0.77271, -0.32370, -0.58475},
        {0.59220, 0.42028, 0.16304, -0.38405},
        {0.04135, 0.04039, 0.00123, -0.00880},
        {0.03694, 0.03680, -0.00300, -0.00117},
        {0.00336, 0.00327, 0.00022, -0.00074},
    },
    {
        {0.99745, -0.41810, -0.75655, 0.49773},
        {0.59220, -0.42028, -0.16304, 0.38405},
        {0.19078, 0.18961, -0.01951, 0.00793},
        {0.13499, 0.12636, -0.03140, 0.03566},
        {0.07054, 0.07049, -0.00175, -0.00210},
    },
    {
        {1.06176, 0.16913, -0.55250, 0.89077},
        {1.03163, 0.96880, 0.23422, -0.26615},
        {0.19078, -0.18961, 0.01951, -0.00793},
        {0.12206, -0.12047, -0.01502, 0.01263},
        {0.04135, -0.04039, -0.00123, 0.00880},
    },
    {
        {1.06176, -0.16913, 0.55250, -0.89077},
        {0.66798, 0.34516, 0.32245, -0.47232},
        {0.13499, -0.12636, 0.03140, -0.03566},
        {0.10564, -0.10495, 0.00143, -0.01198},
        {0.03694, -0.03680, 0.00300, 0.00117},
    },
    {
        {1.03163, -0.96880, -0.23422, 0.26615},
        {0.66798, -0.34516, -0.32245, 0.47232},
        {0.07054, -0.07049, 0.00175, 0.00210},
        {0.03103, -0.03041, -0.00452, 0.00425},
        {0.00336, -0.00327, -0.00022, 0.00074},
    },
};
constexpr int kTypedSlots[kCenters][5] = {
    {10, 11, 0, 12, 13}, {0, 10, 1, 11, 12}, {0, 10, 1, 11, 12},
    {10, 11, 12, 0, 13}, {0, 10, 11, 1, 12}, {0, 10, 11, 1, 12},
};

struct Selection {
  std::vector<int> sections;
  int overflow;
  int components;

  bool mixed() const { return sections.size() == 2; }
  int width() const { return sections.back() * components; }

  std::vector<double> reference(int center) const {
    std::vector<double> values(width());
    for (int j = 0; j < 5; ++j) {
      const int typed = kTypedSlots[center][j];
      const int group = mixed() ? 0 : typed / 10;
      const int slot = sections[group] + (mixed() ? j : typed % 10);
      if (slot < sections[group + 1]) {
        std::copy_n(kValues[center][j], components,
                    values.begin() + slot * components);
      }
    }
    return values;
  }
};

const Selection kAngular{{0, 10, 20}, -1, 4};
const Selection kAngularMixed{{0, 20}, -1, 4};
const Selection kRadial{{0, 10, 20}, -1, 1};

struct Environment {
  std::vector<double> values, derivatives, rij;
  std::vector<int> slots;

  Environment() = default;
  Environment(const Selection& selection, int rows)
      : values(rows * selection.width(), -1.),
        derivatives(values.size() * 3, -1.),
        rij(rows * selection.sections.back() * 3),
        slots(rows * selection.sections.back(), -2) {}

  void check(const Environment& expected, int row = 0) const {
    const auto compare = [row](const auto& actual, const auto& reference) {
      const size_t offset = row * reference.size();
      ASSERT_GE(actual.size(), offset + reference.size());
      for (size_t i = 0; i < reference.size(); ++i) {
        EXPECT_LT(std::abs(actual[offset + i] - reference[i]), 1e-10)
            << "component " << i;
      }
    };
    SCOPED_TRACE(row);
    compare(values, expected.values);
    compare(derivatives, expected.derivatives);
    compare(rij, expected.rij);
    const size_t offset = row * expected.slots.size();
    ASSERT_GE(slots.size(), offset + expected.slots.size());
    for (size_t i = 0; i < expected.slots.size(); ++i) {
      EXPECT_EQ(slots[offset + i], expected.slots[i]) << "slot " << i;
    }
  }
};

Environment raw_row(const Selection& selection, int center) {
  Environment row;
  const auto& coord = two_cells.expected_coordinates;
  const auto types = selection.mixed() ? std::vector<int>(kAtoms, 0)
                                       : two_cells.expected_types;
  EXPECT_EQ(
      format_nlist_i_cpu(row.slots, coord, types, center,
                         image_neighbors[center], kCutoff, selection.sections),
      selection.overflow);
  const auto evaluate = selection.components == 4
                            ? deepmd::env_mat_a_cpu<double>
                            : deepmd::env_mat_r_cpu<double>;
  evaluate(row.values, row.derivatives, row.rij, coord, types, center,
           row.slots, selection.sections, kSmooth, kCutoff);
  return row;
}

void check_derivatives(const Selection& selection,
                       int center,
                       const Environment& row) {
  constexpr double step = 1e-5;
  const auto evaluate = selection.components == 4
                            ? deepmd::env_mat_a_cpu<double>
                            : deepmd::env_mat_r_cpu<double>;
  const auto types = selection.mixed() ? std::vector<int>(kAtoms, 0)
                                       : two_cells.expected_types;
  auto displaced = two_cells.expected_coordinates;
  auto values_at = [&](int index, double delta) {
    displaced[index] = two_cells.expected_coordinates[index] + delta;
    std::vector<double> values, derivatives, rij;
    evaluate(values, derivatives, rij, displaced, types, center, row.slots,
             selection.sections, kSmooth, kCutoff);
    displaced[index] = two_cells.expected_coordinates[index];
    return values;
  };
  for (size_t slot = 0; slot < row.slots.size(); ++slot) {
    const int neighbor = row.slots[slot];
    if (neighbor < 0) {
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      const auto plus = values_at(3 * neighbor + d, step);
      const auto minus = values_at(3 * neighbor + d, -step);
      ASSERT_EQ(plus.size(), row.values.size());
      ASSERT_EQ(minus.size(), row.values.size());
      for (int c = 0; c < selection.components; ++c) {
        const int k = slot * selection.components + c;
        // Translating the neighbor gives the negative center derivative.
        const double slope = (minus[k] - plus[k]) / (2 * step);
        EXPECT_LT(std::abs(slope - row.derivatives[3 * k + d]), 1e-5)
            << "slot " << slot << ", component " << c << ", axis " << d;
      }
    }
  }
}

void check_rows(const Selection& selection) {
  SimulationRegion<double> region;
  region.reinitBox(two_cells.box.data());
  const auto local = deepmd_test::full_neighbors(kCenters);
  const auto evaluate = selection.components == 4 ? env_mat_a : env_mat_r;
  const int groups = selection.sections.size() - 1;
  const std::vector<int> empty_sections(groups + 1, 0);
  for (int i = 0; i < kCenters; ++i) {
    SCOPED_TRACE(i);
    const auto row = raw_row(selection, i);
    ASSERT_EQ(row.slots.size(), selection.sections.back());
    ASSERT_EQ(row.values.size(), selection.width());
    ASSERT_EQ(row.derivatives.size(), 3 * row.values.size());
    ASSERT_EQ(row.rij.size(), 3 * row.slots.size());
    const auto reference = selection.reference(i);
    expect_components(row.values, reference);
    for (bool periodic : {false, true}) {
      SCOPED_TRACE(periodic);
      const auto& coord =
          periodic ? two_cells.coordinates : two_cells.expected_coordinates;
      const auto& physical =
          periodic ? two_cells.types : two_cells.expected_types;
      const auto types =
          selection.mixed() ? std::vector<int>(physical.size(), 0) : physical;
      std::vector<int> slots = row.slots;
      if (periodic) {
        std::vector<int> radial;
        ASSERT_EQ(format_nlist_i_fill_a(slots, radial, coord, groups, types,
                                        region, true, i, local[i], {}, kCutoff,
                                        selection.sections, empty_sections),
                  selection.overflow);
      }
      Environment actual;
      evaluate(actual.values, actual.derivatives, actual.rij, coord, groups,
               types, region, periodic, i, slots, selection.sections, kSmooth,
               kCutoff);
      expect_components(actual.values, reference);
      expect_components(actual.values, row.values, 1e-10);
      expect_components(actual.derivatives, row.derivatives, 1e-10);
      expect_components(actual.rij, row.rij, 1e-10);
    }
    if (selection.overflow == -1) {
      check_derivatives(selection, i, row);
    }
  }
}

TEST(TestEnvMatA, rows) {
  check_rows(kAngular);
  check_rows({{0, 2, 4}, 1, 4});
}

TEST(TestEnvMatAMix, rows) {
  check_rows(kAngularMixed);
  check_rows({{0, 4}, 0, 4});
}

TEST(TestEnvMatR, rows) {
  check_rows(kRadial);

  // Double-precision env_mat preserves narrow FP64 switching intervals.
  SimulationRegion<double> region;
  region.reinitBox(two_cells.box.data());
  const std::vector<double> posi = {0., 0., 0., 3., 0., 0.};
  const std::vector<int> types = {0, 0}, slots = {1}, sec = {0, 1};
  const double half_width = 0x1p-26;
  const double expected_dsw = -15. / (16. * half_width);
  for (bool angular : {false, true}) {
    std::vector<double> values, deriv, rij;
    if (angular) {
      env_mat_a(values, deriv, rij, posi, 1, types, region, false, 0, slots,
                sec, 3. - half_width, 3. + half_width);
    } else {
      env_mat_r(values, deriv, rij, posi, 1, types, region, false, 0, slots,
                sec, 3. - half_width, 3. + half_width);
    }
    EXPECT_DOUBLE_EQ(values[0], 0.5 / 3.);
    EXPECT_NEAR(deriv[0], 0.5 / 9. - expected_dsw / 3., 1e-6);
  }

  // Near-endpoint evaluations stay within [0, 1] without derivative sign flip.
  std::vector<float> vf, df, rf;
  const float r_hi = 1.f - 0x1p-22f;
  deepmd::env_mat_r_cpu<float>(vf, df, rf, {0.f, 0.f, 0.f, r_hi, 0.f, 0.f},
                               types, 0, slots, sec, 0.f, 1.f);
  EXPECT_GT(vf[0], 0.f);
  EXPECT_LT(vf[0], 1e-18f);
  EXPECT_GT(df[0], 0.f);
  EXPECT_LT(df[0], 1e-11f);

  const float r_lo = std::nextafter(0.8f, 6.f);
  deepmd::env_mat_r_cpu<float>(vf, df, rf, {0.f, 0.f, 0.f, r_lo, 0.f, 0.f},
                               types, 0, slots, sec, 0.8f, 6.f);
  EXPECT_LE(vf[0], 1.f / r_lo);

  double sw = 0., dsw = 0.;
  deepmd::spline3_switch(sw, dsw, std::nextafter(0.8, 6.), 0.8, 6.);
  EXPECT_LE(sw, 1.);
  EXPECT_LT(dsw, 0.);
  deepmd::cos_switch(sw, dsw, 6. - 1e-8, 0.8, 6.);
  EXPECT_GT(sw, 0.);
  EXPECT_LT(dsw, 0.);
}

struct Batch {
  const Selection& selection;
  int frames;
  BatchedNeighborRows neighbors;
  std::vector<double> coord, mean, deviation;
  std::vector<int> types, selection_types;

  Batch(const Selection& sample, int count)
      : selection(sample),
        frames(count),
        neighbors(count),
        coord(repeat_vector(two_cells.expected_coordinates, frames)),
        mean(2 * selection.width()),
        deviation(mean.size()),
        types(repeat_vector(two_cells.expected_types, frames)),
        selection_types(frames * kAtoms, 0) {
    for (size_t k = 0; k < mean.size(); ++k) {
      const int type = k / selection.width();
      mean[k] = 0.125 * (type + 1) + 0.001 * (k % 17);
      deviation[k] = 0.75 + 0.5 * type + 0.01 * (k % 11);
    }
    if (frames == 1) {
      return;
    }
    // The second frame presents the centers out of order and omits the
    // first candidate of center zero. Output remains in center order.
    const int last = 2 * kCenters - 1;
    std::swap(neighbors.centers[kCenters], neighbors.centers[last]);
    std::swap(neighbors.rows[kCenters], neighbors.rows[last]);
    ++neighbors.rows[last];
    --neighbors.counts[last];
    neighbors.add_neighbor_flags();
    types[0] = -1;
    if (selection.mixed()) {
      std::fill(types.begin() + kCenters, types.begin() + kAtoms, 0);
      std::fill_n(types.begin() + kAtoms, kCenters, 1);
      // Atom 32 remains a candidate in both frames but only participates in
      // the first. Center one stays active even with a negative selection type.
      selection_types[kAtoms + 32] = -1;
      selection_types[kAtoms + 1] = -1;
      return;
    }
    for (int i = 0; i < kAtoms; ++i) {
      const int offset = 3 * (kAtoms + i);
      coord[offset] += 0.01 * (i + 1);
      coord[offset + 1] -= 0.02 * (i % 3);
      coord[offset + 2] += 0.015 * (i % 5);
    }
  }

  Environment cpu(const BatchedNeighborRows& input,
                  int first,
                  int count) const {
    Environment output(selection, count * kCenters);
    const auto* positions = coord.data() + first * kAtoms * 3;
    const auto* species = types.data() + first * kAtoms;
    if (selection.components == 4) {
      const auto* groups =
          selection.mixed() ? selection_types.data() + first * kAtoms : nullptr;
      deepmd::prod_env_mat_a_cpu(
          output.values.data(), output.derivatives.data(), output.rij.data(),
          output.slots.data(), positions, species, input.list, 0, mean.data(),
          deviation.data(), kCenters, kAtoms, count, kCutoff, kSmooth,
          selection.sections, groups);
    } else {
      deepmd::prod_env_mat_r_cpu(
          output.values.data(), output.derivatives.data(), output.rij.data(),
          output.slots.data(), positions, species, input.list, 0, mean.data(),
          deviation.data(), kCenters, kAtoms, count, kCutoff, kSmooth,
          selection.sections);
    }
    return output;
  }

  void check_output(const Environment& output) const {
    if (frames > 1) {
      // Physical center types determine row validity under mixed quotas.
      for (int k = 0; k < selection.sections.back(); ++k) {
        EXPECT_EQ(output.slots[k], -1);
        for (int d = 0; d < 3; ++d) {
          EXPECT_EQ(output.rij[k * 3 + d], 0.);
        }
      }
      for (int k = 0; k < selection.width(); ++k) {
        EXPECT_EQ(output.values[k], 0.);
        for (int d = 0; d < 3; ++d) {
          EXPECT_EQ(output.derivatives[k * 3 + d], 0.);
        }
      }
      for (int frame = 0; frame < frames; ++frame) {
        BatchedNeighborRows single;
        if (frame == 1) {
          ++single.rows[0];
          --single.counts[0];
        }
        output.check(cpu(single, frame, 1), frame);
      }
      return;
    }
    for (int i = 0; i < kCenters; ++i) {
      auto row = raw_row(selection, i);
      const auto reference = selection.reference(i);
      ASSERT_EQ(row.values.size(), reference.size());
      ASSERT_EQ(row.derivatives.size(), 3 * reference.size());
      ASSERT_EQ(row.slots.size(), selection.sections.back());
      ASSERT_EQ(row.rij.size(), 3 * row.slots.size());
      const int offset = types[i] * selection.width();
      for (int k = 0; k < selection.width(); ++k) {
        const int j = offset + k;
        const bool empty = row.slots[k / selection.components] < 0;
        const double value = empty ? 0. : row.values[k];
        row.values[k] = (value - mean[j]) / deviation[j];
        for (int d = 0; d < 3; ++d) {
          double& derivative = row.derivatives[3 * k + d];
          derivative = empty ? 0. : derivative / deviation[j];
        }
        const double raw =
            output.values[i * selection.width() + k] * deviation[j] + mean[j];
        EXPECT_LT(std::abs(raw - reference[k]), 1e-5) << i << ", " << k;
      }
      output.check(row, i);
    }
  }
};

void check_mapping(const std::vector<int>& slots,
                   const std::vector<int>& types,
                   const bool* mask) {
  constexpr int owners[kCenters][5] = {{1, 2, 3, 4, 5}, {0, 2, 3, 4, 5},
                                       {0, 1, 3, 4, 5}, {4, 5, 2, 0, 1},
                                       {3, 5, 2, 0, 1}, {3, 4, 2, 0, 1}};
  for (int i = 0; i < kCenters; ++i) {
    for (int j = 0; j < kAngularMixed.sections.back(); ++j) {
      const int k = i * kAngularMixed.sections.back() + j;
      const int owner = j < 5 ? owners[i][j] : -1;
      EXPECT_EQ(slots[k], owner) << k;
      EXPECT_EQ(types[k], owner < 0 ? 2 : two_cells.types[owner]) << k;
      EXPECT_EQ(mask[k], owner >= 0) << k;
    }
  }
}

void check_cpu(const Selection& selection) {
  for (int frames : {1, 2}) {
    SCOPED_TRACE(frames);
    Batch batch(selection, frames);
    auto output = batch.cpu(batch.neighbors, 0, frames);
    batch.check_output(output);
    if (selection.mixed() && frames == 1) {
      std::vector<int> types(output.slots.size());
      auto mask = std::make_unique<bool[]>(types.size());
      deepmd::use_nei_info_cpu(output.slots.data(), types.data(), mask.get(),
                               two_cells.types.data(),
                               two_cells.expected_owners.data(), kCenters,
                               selection.sections.back(), 2, true);
      check_mapping(output.slots, types, mask.get());
    }
  }
}

TEST(TestEnvMatA, invalid_rows) {
  Batch batch(kAngular, 1);
  auto& rows = batch.neighbors;
  const auto evaluate = [&] { return batch.cpu(rows, 0, 1); };
  --rows.list.inum;
  EXPECT_THROW(evaluate(), deepmd::deepmd_exception);
  ++rows.list.inum;
  for (int invalid : {-1, 1, kCenters}) {
    rows.centers[0] = invalid;
    EXPECT_THROW(evaluate(), deepmd::deepmd_exception);
  }
  rows.centers[0] = 0;
  rows.neighbors[0][0] = kAtoms;
  EXPECT_THROW(evaluate(), deepmd::deepmd_exception);
  rows.neighbors[0][0] = 32;
  batch.types[32] = 2;
  EXPECT_THROW(evaluate(), deepmd::deepmd_exception);
}

TEST(TestEnvMatA, prod_cpu) { check_cpu(kAngular); }
TEST(TestEnvMatAMix, prod_cpu) { check_cpu(kAngularMixed); }
TEST(TestEnvMatR, prod_cpu) { check_cpu(kRadial); }

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;
using deepmd_test::kRowCapacity;

void check_gpu(const Selection& selection) {
  for (int frames : {1, 2}) {
    SCOPED_TRACE(frames);
    Batch batch(selection, frames);
    auto& input = batch.neighbors.list;
    ASSERT_LE(deepmd::max_numneigh(input), kRowCapacity);
    const deepmd::NeighborSortWorkspace layout(
        frames, kCenters, selection.sections.size(), kRowCapacity);
    deepmd_test::DeviceNeighbors rows(input, kRowCapacity, layout);
    DeviceBuffer<double> positions(batch.coord), mean(batch.mean),
        deviation(batch.deviation);
    DeviceBuffer<int> species(batch.types);
    Environment output(selection, frames * kCenters);
    DeviceBuffer<double> values(output.values.size()),
        derivatives(output.derivatives.size()), rij(output.rij.size());
    DeviceBuffer<int> slots(output.slots.size());
    if (selection.components == 4) {
      DeviceBuffer<int> groups(batch.selection_types);
      deepmd::prod_env_mat_a_gpu(
          values.data(), derivatives.data(), rij.data(), slots.data(),
          positions.data(), species.data(), rows.list, rows.scratch.data(),
          rows.keys.data(), kRowCapacity, mean.data(), deviation.data(),
          kCenters, kAtoms, frames, kCutoff, kSmooth, selection.sections,
          selection.mixed() ? groups.data() : nullptr);
    } else {
      deepmd::prod_env_mat_r_gpu(
          values.data(), derivatives.data(), rij.data(), slots.data(),
          positions.data(), species.data(), rows.list, rows.scratch.data(),
          rows.keys.data(), kRowCapacity, mean.data(), deviation.data(),
          kCenters, kAtoms, frames, kCutoff, kSmooth, selection.sections);
    }
    deepmd::memcpy_device_to_host(values.data(), output.values);
    deepmd::memcpy_device_to_host(derivatives.data(), output.derivatives);
    deepmd::memcpy_device_to_host(rij.data(), output.rij);
    deepmd::memcpy_device_to_host(slots.data(), output.slots);
    batch.check_output(output);
    if (selection.mixed() && frames == 1) {
      DeviceBuffer<int> mapping(two_cells.expected_owners);
      DeviceBuffer<int> types(output.slots.size());
      DeviceBuffer<bool> mask(output.slots.size());
      deepmd::use_nei_info_gpu(slots.data(), types.data(), mask.data(),
                               species.data(), mapping.data(), kCenters,
                               selection.sections.back(), 2, true);
      std::vector<int> physical(output.slots.size());
      auto valid = std::make_unique<bool[]>(physical.size());
      deepmd::memcpy_device_to_host(slots.data(), output.slots);
      deepmd::memcpy_device_to_host(types.data(), physical);
      deepmd::memcpy_device_to_host(mask.data(), valid.get(), physical.size());
      check_mapping(output.slots, physical, valid.get());
    }
  }
}

TEST(TestEnvMatA, prod_gpu) { check_gpu(kAngular); }
TEST(TestEnvMatAMix, prod_gpu) { check_gpu(kAngularMixed); }
TEST(TestEnvMatR, prod_gpu) { check_gpu(kRadial); }
#endif

}  // namespace
