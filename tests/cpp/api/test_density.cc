// SPDX-License-Identifier: LGPL-3.0-or-later
#include <string_view>

#include "expected_ref.h"
#include "results.h"

namespace {
using namespace deepmd_test;

void check_signature(const DP_EntryInfo& selected) {
  const auto* end = selected.inputs + selected.input_count;
  const auto* grid = std::find_if(selected.inputs, end, [](const auto& input) {
    return std::string_view(input.name) == "grid";
  });
  check(grid != end && grid->rank == 2 &&
            std::string_view(grid->axes[0]) == "point" &&
            std::string_view(grid->axes[1]) == "xyz",
        "Expected Cartesian grid points");
  check(selected.output_count == 1, "Expected one density output");
  const auto& output = selected.outputs[0];
  check(std::string_view(output.name) == "density" && output.rank == 1 &&
            std::string_view(output.axes[0]) == "point" &&
            output.distribution == DP_OWNED_ROWS && output.validity &&
            std::string_view(output.validity) == "valid:density",
        "Missing density point axis or validity declaration");
}

void check_offsets(const DP_View* view, int64_t split) {
  if (!split) {
    check(!view, "Unexpected offsets for equal-width rows");
    return;
  }
  check(view && view->layout.device.kind == DP_CPU &&
            view->layout.dtype == DP_INT64 && !view->layout.strides &&
            view->layout.accessible_bytes >= 3 * sizeof(int64_t),
        "Expected host int64 boundaries");
  check_shape(*view, {3});
  const auto* bounds = static_cast<const int64_t*>(view->data);
  check(bounds[0] == 0 && bounds[1] == split && bounds[2] == 5,
        "Incorrect frame boundaries");
}

void check_density(const deepmd::Result& result,
                   int64_t slots,
                   int64_t points,
                   const double* expected) {
  const auto output = result.get_output("density");
  check_offsets(output.slot_offsets, slots);
  check_offsets(output.point_offsets, points);
  check(!output.row_map && !output.contributors && output.valid &&
            output.valid->layout.dtype == DP_BOOL &&
            !output.valid->layout.strides,
        "Density must have point validity in caller order");
  for (const auto* view : {&output.values, output.valid}) {
    if (points) {
      check_shape(*view, {5});
    } else {
      check_shape(*view, {2, 1});
    }
  }
  const size_t count = points ? 5 : 2;
  const auto* valid = static_cast<const uint8_t*>(output.valid->data);
  for (size_t i = 0; i < count; ++i) {
    check(valid[i] == (expected != nullptr), "Incorrect point validity");
  }
  if (expected) {
    compare("density", values(result, "density", count), expected, count);
  }
}

void density(const std::string& directory) {
  ExpectedRef reference;
  reference.load(directory + "/density.expected");
  auto xyz = reference.get("open", "xyz");
  auto types = reference.get<int64_t>("open", "types");
  auto grid = reference.get("open", "grid");
  const auto expected = reference.get("open", "density");
  check(xyz.size() == 15 && types.size() == 5 && grid.size() == 15 &&
            expected.size() == 5,
        "Invalid density sample");
  const int64_t shape[] = {5, 3}, flags[] = {2, 3};
  int64_t slots[] = {0, 2, 5}, points[] = {0, 1, 5};
  const uint8_t pbc[2][3]{};
  DP_View positions{
      xyz.data(),
      {cpu, DP_FLOAT64, 2, shape, nullptr, xyz.size() * sizeof(double)}};
  DP_Input query{"grid", {grid.data(), positions.layout}, nullptr, nullptr};
  const DP_View atoms{slots,
                      {cpu, DP_INT64, 1, shape + 1, nullptr, sizeof slots}};
  const DP_View queries{points, atoms.layout};
  DP_OutputRequest output{"density", nullptr, nullptr};
  DP_Call call{};
  call.frames.positions = &positions;
  call.frames.atom_types = {
      types.data(),
      {cpu, DP_INT64, 1, shape, nullptr, types.size() * sizeof(int64_t)}};
  call.frames.pbc = {pbc, {cpu, DP_BOOL, 2, flags, nullptr, sizeof pbc}};
  call.frames.inputs = &query;
  call.frames.input_count = 1;
  call.frames.slot_offsets = &atoms;
  call.frames.point_offsets = &queries;
  call.outputs = &output;
  call.output_count = 1;

  deepmd::Program program(directory + "/density.pt2");
  const auto& selected = entry(program, DP_OPEN);
  check_signature(selected);
  deepmd::Session session(program, selected.entry_id, cpu);
  {
    deepmd::Program excluded(directory + "/density_excluded.pt2");
    deepmd::Session masked(excluded, entry(excluded, DP_OPEN).entry_id, cpu);
    check_density(masked.evaluate(call), 2, 1, nullptr);
  }

  // The first query of each frame is shared. Without point offsets the
  // output retains its frame dimension even when atom slots are packed.
  const int64_t explicit_grid[] = {2, 1, 3};
  call.frames.point_offsets = nullptr;
  query.values.layout.shape = explicit_grid + 1;
  check_density(session.evaluate(call), 2, 0, expected.data());
  const int64_t strides[] = {6, 3, 1};
  const double distinct[] = {expected[0], expected[2]};
  query.values.layout.shape = explicit_grid;
  query.values.layout.rank = 3;
  query.values.layout.strides = strides;
  check_density(session.evaluate(call), 2, 0, distinct);
  query.values.layout = positions.layout;
  call.frames.point_offsets = &queries;

  // Omit the trailing vacancy for equal-width atoms.
  const int64_t compact[] = {2, 2, 3};
  call.frames.slot_offsets = nullptr;
  positions.layout.shape = compact;
  positions.layout.rank = 3;
  call.frames.atom_types.layout.shape = compact;
  call.frames.atom_types.layout.rank = 2;
  check_density(session.evaluate(call), 0, 1, expected.data());
  positions.layout = query.values.layout;
  call.frames.atom_types.layout.shape = shape;
  call.frames.atom_types.layout.rank = 1;
  call.frames.slot_offsets = &atoms;

  uint8_t present[] = {1, 1, 1, 1, 1};
  const DP_View rows{present,
                     {cpu, DP_BOOL, 1, shape, nullptr, sizeof present}};
  query.row_present = &rows;
  auto original = session.evaluate(call);
  check_density(original, 2, 1, expected.data());

  // Rotate both frames in place, keeping all addresses and sizes fixed.
  std::rotate(xyz.begin(), xyz.begin() + 6, xyz.end());
  std::rotate(types.begin(), types.begin() + 2, types.end());
  std::rotate(grid.begin(), grid.begin() + 3, grid.end());
  slots[1] = 3;
  points[1] = 4;
  double data[5];
  std::fill_n(data, 5, 42.);
  uint8_t mask[5]{};
  DP_Buffer buffer{data, {cpu, DP_FLOAT64, 1, shape, nullptr, sizeof data}};
  DP_Buffer validity{mask, {cpu, DP_BOOL, 1, shape, nullptr, sizeof mask}};
  output = {"density", &buffer, &validity};
  const auto invalid = [&](DP_Status status) {
    reject(status, [&] { session.evaluate(call); });
    for (int i = 0; i < 5; ++i) {
      check(data[i] == 42. && mask[i] == 0, "Rejected call wrote an output");
    }
  };
  types.back() = 2;  // The reserved point type cannot be a source atom.
  invalid(DP_INVALID_ARGUMENT);
  types.back() = 1;
  // A vacancy at atom slot 2 cannot excuse a missing point at row 2.
  present[2] = 0;
  invalid(DP_INVALID_ARGUMENT);
  present[2] = 1;
  present[4] = 0;
  invalid(DP_INVALID_ARGUMENT);
  present[4] = 1;
  points[1] = 5;
  invalid(DP_INVALID_ARGUMENT);
  points[1] = 4;
  validity.layout.accessible_bytes = sizeof mask - 1;
  invalid(DP_INSUFFICIENT_CAPACITY);
  validity.layout.accessible_bytes = sizeof mask;
  auto swapped = session.evaluate(call);
  session.close();
  const auto result = swapped.get_output("density");
  check(
      result.values.data == data && result.valid && result.valid->data == mask,
      "Retry did not use both caller buffers");
  const double reversed[] = {expected[1], expected[2], expected[3], expected[4],
                             expected[0]};
  check_density(swapped, 3, 4, reversed);
  check_density(original, 2, 1, expected.data());
}
}  // namespace

int main(int, char** argv) { density(argv[1]); }
