// SPDX-License-Identifier: LGPL-3.0-or-later
#include "ops/deviation.h"

#include <deepmd/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "error.h"
#include "runtime/session/layout.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include "runtime/storage/streams.h"
#include "runtime/storage/views.h"
#endif

namespace {
using deepmd::require;
using deepmd::deviation::Comparison;
using deepmd::deviation::Member;
using deepmd::deviation::Moments;
using deepmd::deviation::Strides;
using deepmd::runtime::validate;

bool same_shape(const DP_Layout& a, const DP_Layout& b) {
  return a.rank == b.rank && std::equal(a.shape, a.shape + a.rank, b.shape);
}

Strides row_strides(const DP_Layout& layout, uint32_t axes, uint64_t width) {
  if (layout.strides) {
    return {static_cast<uint64_t>(layout.strides[0]),
            axes == 2 ? static_cast<uint64_t>(layout.strides[1]) : 0};
  }
  return axes == 2 ? Strides{width * layout.shape[1], width}
                   : Strides{width, 0};
}

template <int Width>
void compare_cpu(const Comparison& input,
                 const Member* members,
                 const char* quantity) {
  for (uint64_t row = 0; row < input.rows; ++row) {
    const uint64_t f = row / input.sites;
    const uint64_t i = row % input.sites;
    const auto atoms = input.atom_counts.data ? input.atom_counts.at(f, i) : 1;
    require(atoms >= 0, "Expected nonnegative atom counts");
    const bool selected =
        atoms && (!input.selection.data || input.selection.at(f, i));
    double value = 0.;
    if (selected) {
      Moments<Width> state{};
      for (uint64_t m = 0; m < input.member_count; ++m) {
        if (!state.add(members[m], m, f, i, atoms)) {
          throw deepmd::Failure(DP_INVALID_ARGUMENT,
                                "Non-finite " + std::string(quantity) +
                                    " in member " + std::to_string(m) +
                                    ", row " + std::to_string(row));
        }
      }
      value = state.result(input.member_count, input.level);
      require(std::isfinite(value), "Non-finite model deviation");
    }
    input.values.at(f, i) = value;
    input.valid.at(f, i) = selected;
  }
}

template <int Width>
void compare(const DP_Comparison& input, const DP_Destination& output) {
  const auto& rows = output.values.layout;
  const bool cuda = rows.device.kind == DP_CUDA;
  require(cuda == (input.stream != nullptr) &&
              cuda == (output.error_flag != nullptr),
          "Only CUDA comparisons require a stream and a shared error flag");
#ifdef DEEPMD_TORCH_HAS_CUDA
  const auto device = deepmd::runtime::execution_device(rows.device);
  const auto check_device = [&](const auto& array) {
    deepmd::runtime::check_device_address(array.data, array.layout, device);
  };
#else
  const auto check_device = [](const auto& array) {
    if (array.layout.device.kind != DP_CPU || array.layout.device.index != 0) {
      throw deepmd::Failure(DP_UNSUPPORTED, "Expected CPU deviation arrays");
    }
  };
#endif
  check_device(output.values);
  check_device(output.valid);
  const auto values = validate(output.values, "deviation values");
  const auto validity = validate(output.valid, "deviation validity");
  require(!values.overlaps(validity), "Deviation buffers overlap");
  require(rows.rank && rows.dtype == DP_FLOAT64 &&
              output.valid.layout.dtype == DP_BOOL &&
              same_shape(rows, output.valid.layout),
          "Expected equally shaped float64 and bool deviation buffers");
  require(rows.rank == 1 || (Width == 3 && rows.rank == 2),
          "Expected one deviation per frame or force row");
  deepmd::runtime::Span failure{};
  if (output.error_flag) {
    const auto& flag = *output.error_flag;
    check_device(flag);
    failure = validate(flag, "deviation error flag");
    require(flag.layout.dtype == DP_INT32 && flag.layout.rank == 1 &&
                flag.layout.shape[0] == 1,
            "Expected a CUDA int32 error flag with shape (1,)");
    require(!values.overlaps(failure) && !validity.overlaps(failure),
            "Deviation error flag overlaps an output buffer");
  }
  const auto check_input = [&](const DP_View& view, const char* name) {
    check_device(view);
    const auto storage = validate(view, name);
    require(!values.overlaps(storage) && !validity.overlaps(storage) &&
                !failure.overlaps(storage),
            "Deviation input and output buffers overlap");
  };

  Comparison data{};
  data.sites = rows.rank == 2 ? rows.shape[1] : 1;
  data.rows = rows.shape[0] * data.sites;
  data.member_count = input.member_count;
  data.level = input.relative_level ? *input.relative_level : 0.;
  data.values = {static_cast<double*>(output.values.data),
                 row_strides(rows, rows.rank, 1)};
  data.valid = {static_cast<uint8_t*>(output.valid.data),
                row_strides(output.valid.layout, rows.rank, 1)};
  if (input.valid) {
    check_input(*input.valid, "valid");
    require(input.valid->layout.dtype == DP_BOOL &&
                same_shape(rows, input.valid->layout),
            "Expected one bool per frame or force row");
    data.selection = {static_cast<const uint8_t*>(input.valid->data),
                      row_strides(input.valid->layout, rows.rank, 1)};
  }
  if constexpr (Width == 3) {
    require(!input.atom_counts, "Force deviations do not use atom counts");
  } else {
    require(input.atom_counts, "Frame deviations require atom counts");
    check_input(*input.atom_counts, "atom_counts");
    const auto& counts = *input.atom_counts;
    require(counts.layout.dtype == DP_INT64 && same_shape(rows, counts.layout),
            "Expected one int64 atom count per frame");
    data.atom_counts = {static_cast<const int64_t*>(counts.data),
                        row_strides(counts.layout, rows.rank, 1)};
  }

  // Copy rank and stride metadata before enqueuing any work. A member can
  // borrow interleaved force rows without materializing a contiguous array.
  constexpr int components = Width == 9 ? 2 : Width == 3 ? 1 : 0;
  std::vector<Member> members;
  members.reserve(input.member_count);
  for (uint64_t m = 0; m < input.member_count; ++m) {
    const auto& member = input.members[m];
    check_input(member, input.quantity);
    const auto& layout = member.layout;
    if ((layout.dtype != DP_FLOAT32 && layout.dtype != DP_FLOAT64) ||
        layout.rank != rows.rank + components ||
        !std::equal(rows.shape, rows.shape + rows.rank, layout.shape) ||
        !std::all_of(layout.shape + rows.rank, layout.shape + layout.rank,
                     [](int64_t n) { return n == 3; })) {
      throw deepmd::Failure(DP_INVALID_ARGUMENT,
                            "Incompatible " + std::string(input.quantity) +
                                " layout for member " + std::to_string(m));
    }
    const auto* strides = layout.strides;
    const uint64_t matrix_row = strides && Width == 9 ? strides[1] : 3;
    const uint64_t component = strides ? strides[layout.rank - 1] : 1;
    members.push_back({member.data, row_strides(layout, rows.rank, Width),
                       matrix_row, component, layout.dtype == DP_FLOAT32});
  }
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (cuda) {
    const auto stream = deepmd::runtime::device_stream(device, input.stream);
    c10::StreamGuard guard(stream);
    deepmd::deviation::compare_cuda(
        data, members.data(), Width,
        static_cast<int32_t*>(output.error_flag->data),
        deepmd::runtime::native_stream(stream));
    return;
  }
#endif
  compare_cpu<Width>(data, members.data(), input.quantity);
}
}  // namespace

DP_Status dp_deviation(uint32_t abi,
                       const DP_Comparison* comparison,
                       const DP_Destination* destination,
                       DP_Error* error) {
  if (abi != DP_ABI_VERSION) {
    return DP_ABI_MISMATCH;
  }
  return deepmd::checked(error, [&] {
    require(comparison && destination && comparison->quantity &&
                comparison->members && comparison->member_count,
            "Specify a quantity, ensemble members and deviation buffers");
    const auto* level = comparison->relative_level;
    require(!level || (std::isfinite(*level) && *level > 0.),
            "Expected a finite positive relative deviation level");
    const std::string_view name = comparison->quantity;
    if (name == "virial") {
      compare<9>(*comparison, *destination);
    } else if (name == "energy") {
      compare<1>(*comparison, *destination);
    } else {
      require(name == "force" || name == "force_mag",
              "Expected energy, virial, force or force_mag");
      compare<3>(*comparison, *destination);
    }
  });
}
