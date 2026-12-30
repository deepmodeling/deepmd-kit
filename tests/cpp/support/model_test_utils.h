// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <random>

#include "test_utils.h"

namespace deepmd_test {

template <typename Evaluate>
void expect_error(Evaluate evaluate, const std::string& reason) {
  try {
    evaluate();
    FAIL() << "Expected " << reason;
  } catch (const deepmd::deepmd_exception& e) {
    EXPECT_NE(std::string(e.what()).find(reason), std::string::npos)
        << e.what();
  }
}
struct Tolerance {
  double absolute, relative = 0;

  double operator()(double value) const {
    return absolute + relative * std::abs(value);
  }
};

// At 0.9 angstrom, one float32 ULP of the Ni-Ni force exceeds 1e-4.
// Scale the tolerance with magnitude and retain an absolute floor near zero.
template <typename T>
inline constexpr Tolerance zbl_tolerance{epsilon<T>,
                                         std::is_same_v<T, float> ? 5e-7 : 0.};

template <typename T, typename U>
void compare_field(const char* field,
                   const std::vector<T>& actual,
                   const std::vector<U>& expected,
                   Tolerance tolerance) {
  SCOPED_TRACE(field);
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_LT(std::abs(actual[i] - expected[i]), tolerance(expected[i]))
        << "index " << i;
  }
}

}  // namespace deepmd_test

template <typename VALUETYPE>
void check_filtered_totals(double energy,
                           const std::vector<VALUETYPE>& virial,
                           double live_energy,
                           const std::vector<VALUETYPE>& live_virial) {
  EXPECT_NEAR(energy, live_energy, deepmd_test::epsilon<VALUETYPE>);
  ASSERT_EQ(virial.size(), 9u);
  ASSERT_EQ(live_virial.size(), 9u);
  for (std::size_t i = 0; i < virial.size(); ++i) {
    EXPECT_NEAR(virial[i], live_virial[i], deepmd_test::epsilon<VALUETYPE>);
  }
}

template <typename VALUETYPE>
void check_removed_atom(const std::vector<VALUETYPE>& rows,
                        const std::vector<VALUETYPE>& live,
                        int width) {
  ASSERT_EQ(rows.size(), live.size() + width);
  for (int i = 0; i < width; ++i) {
    EXPECT_EQ(rows[i], 0);
  }
  for (std::size_t i = 0; i < live.size(); ++i) {
    EXPECT_NEAR(rows[i + width], live[i], deepmd_test::epsilon<VALUETYPE>);
  }
}

// Interleave real neighbors with padding to exercise sorting and truncation.
inline void pad_shuffle_nlist(std::vector<std::vector<int>>& rows, int extra) {
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto& row = rows[i];
    row.insert(row.end(), extra, -1);
    std::minstd_rand rng(42 + static_cast<unsigned int>(i));
    for (std::size_t remaining = row.size(); remaining > 1; --remaining) {
      std::swap(row[remaining - 1], row[rng() % remaining]);
    }
  }
}
