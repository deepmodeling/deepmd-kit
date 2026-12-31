// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "c_strings.h"
#include "deepmd.hpp"
#include "spin_reference.h"

namespace {

using namespace deepmd_test;

template <typename T, typename Compute>
void check_spin(DP_DeepSpin* handle,
                deepmd::hpp::DeepSpin& wrapper,
                const deepmd_test::ExpectedRef& reference,
                Compute compute,
                double tolerance,
                double atomic_tolerance) {
  auto frame = virtual_frame<T>();
  const int n = frame.types.size();
  const auto nan = std::numeric_limits<T>::quiet_NaN();
  for (const std::string section : {"pbc", "nopbc"}) {
    SCOPED_TRACE(section);
    if (section == "nopbc") {
      frame.box.clear();
    }
    SpinOutput<double> ref;
    ASSERT_NO_FATAL_FAILURE(read_spin_reference(ref, reference, section, n));
    SpinOutput<T> raw;
    raw.force.assign(n * 3, nan);
    raw.magnetic.assign(n * 3, nan);
    raw.virial.assign(9, nan);
    raw.sites.assign(n, nan);
    raw.tensors.assign(n * 9, nan);
    compute(handle, 1, n, frame.coord.data(), frame.spin.data(),
            frame.types.data(), frame.box.empty() ? nullptr : frame.box.data(),
            nullptr, nullptr, &raw.energy, raw.force.data(),
            raw.magnetic.data(), raw.virial.data(), raw.sites.data(),
            raw.tensors.data());
    ASSERT_EQ(read_string(DP_DeepSpinCheckOK(handle)), "");
    raw.check(ref, {tolerance});
    raw.check_atomic(ref, {atomic_tolerance});

    const auto check_wrapper = [&](const auto&... list) {
      SpinOutput<T> totals, atomic;
      wrapper.compute(totals.energy, totals.force, totals.magnetic,
                      totals.virial, frame.coord, frame.spin, frame.types,
                      frame.box, list...);
      totals.check(ref);
      wrapper.compute(atomic.energy, atomic.force, atomic.magnetic,
                      atomic.virial, atomic.sites, atomic.tensors, frame.coord,
                      frame.spin, frame.types, frame.box, list...);
      atomic.check(ref);
      atomic.check_atomic(ref);
    };
    check_wrapper();
    if (frame.box.empty()) {
      NeighborRows rows(full_neighbors(n));
      const auto list = rows.view<deepmd::hpp::InputNlist>();
      check_wrapper(0, list, 0);
    }
  }
  frame.spin.pop_back();
  SpinOutput<T> invalid;
  EXPECT_THROW(
      wrapper.compute(invalid.energy, invalid.force, invalid.magnetic,
                      invalid.virial, frame.coord, frame.spin, frame.types,
                      universal::cast_values<T>(deeppot_box())),
      deepmd::hpp::deepmd_exception);
}

TEST(DeepSpinC, virtual_spin_with_and_without_periodic_images) {
  const char* model = DP_TEST_MODELS "/deeppot_dpa_spin.pt2";
  std::unique_ptr<DP_DeepSpin, decltype(&DP_DeleteDeepSpin)> dp(
      DP_NewDeepSpin(model), DP_DeleteDeepSpin);
  ASSERT_NE(dp, nullptr);
  ASSERT_EQ(read_string(DP_DeepSpinCheckOK(dp.get())), "");
  EXPECT_EQ(DP_DeepSpinGetCutoff(dp.get()), 6.0);
  EXPECT_EQ(DP_DeepSpinGetNumbTypes(dp.get()), 3);
  EXPECT_EQ(DP_DeepSpinGetNumbTypesSpin(dp.get()), 1);
  EXPECT_EQ(read_string(DP_DeepSpinGetTypeMap(dp.get())), "Ni O H");

  deepmd::hpp::DeepSpin wrapper(model);
  EXPECT_EQ(wrapper.virtual_scale(), (std::vector<double>{0.314, 0., 0.}));
  deepmd_test::ExpectedRef reference;
  reference.load(DP_TEST_MODELS "/deeppot_dpa_spin.expected");
  check_spin<double>(dp.get(), wrapper, reference, DP_DeepSpinCompute2, 1e-10,
                     1e-10);
  check_spin<float>(dp.get(), wrapper, reference, DP_DeepSpinComputef2, 1e-6,
                    1e-5);
}

}  // namespace
