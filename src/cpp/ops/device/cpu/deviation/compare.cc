// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cmath>
#include <string>

#include "ops/deviation/moments.h"
#include "runtime/validation/error.h"

namespace deepmd::deviation {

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

template void compare_cpu<1>(const Comparison&, const Member*, const char*);
template void compare_cpu<3>(const Comparison&, const Member*, const char*);
template void compare_cpu<9>(const Comparison&, const Member*, const char*);

}  // namespace deepmd::deviation
