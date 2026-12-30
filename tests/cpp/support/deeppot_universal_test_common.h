// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "deeppot_universal_data.h"
#include "expected_ref.h"
#include "test_utils.h"

namespace deepmd_test {
namespace universal {

inline void check_reference_size(const DeepPotRef& ref, std::size_t atoms) {
  ASSERT_EQ(ref.atomic_energy.size(), atoms);
  ASSERT_EQ(ref.force.size(), 3 * atoms);
  ASSERT_EQ(ref.atomic_virial.size(), 9 * atoms);
}

inline DeepPotRef fparam_reference() {
  ExpectedRef file;
  file.load(DP_TEST_MODELS "/fparam_aparam_default.expected");
  return read_reference(file, "default");
}

template <typename ValueType>
std::vector<ValueType> cast_values(const std::vector<double>& values) {
  return std::vector<ValueType>(values.begin(), values.end());
}

template <typename ValueType>
void expect_reference(const double energy,
                      const std::vector<ValueType>& force,
                      const std::vector<ValueType>& virial,
                      const DeepPotRef& ref,
                      const double tol) {
  const int natoms = static_cast<int>(force.size() / 3);
  ASSERT_NO_FATAL_FAILURE(check_reference_size(ref, natoms));
  const std::vector<double> expected_virial = total_virial(ref);

  ASSERT_EQ(force.size(), static_cast<size_t>(natoms * 3));
  ASSERT_EQ(virial.size(), 9U);

  EXPECT_NEAR(energy, total_energy(ref), tol);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_NEAR(force[ii], ref.force[ii], tol) << "force " << ii;
  }
  for (size_t ii = 0; ii < 9; ++ii) {
    EXPECT_NEAR(virial[ii], expected_virial[ii], tol) << "virial " << ii;
  }
}

template <typename ValueType>
void expect_atomic_reference(const double energy,
                             const std::vector<ValueType>& force,
                             const std::vector<ValueType>& virial,
                             const std::vector<ValueType>& atomic_energy,
                             const std::vector<ValueType>& atomic_virial,
                             const DeepPotRef& ref,
                             const double tol) {
  const int natoms = static_cast<int>(ref.atomic_energy.size());

  ASSERT_NO_FATAL_FAILURE(expect_reference(energy, force, virial, ref, tol));
  ASSERT_EQ(atomic_energy.size(), static_cast<size_t>(natoms));
  ASSERT_EQ(atomic_virial.size(), static_cast<size_t>(natoms * 9));

  for (int ii = 0; ii < natoms; ++ii) {
    EXPECT_NEAR(atomic_energy[ii], ref.atomic_energy[ii], tol)
        << "atomic_energy " << ii;
  }
  for (int ii = 0; ii < natoms * 9; ++ii) {
    EXPECT_NEAR(atomic_virial[ii], ref.atomic_virial[ii], tol)
        << "atomic_virial " << ii;
  }
}

template <typename T, typename Potential>
void check_finite_difference(Potential& dp,
                             double tolerance = derivative_tolerance<T>) {
  const auto coord = cast_values<T>(deeppot_coord());
  auto box = cast_values<T>(deeppot_box());
  const auto evaluate = [&](const auto& xyz, const auto& cell, auto& force,
                            auto& virial) {
    double energy;
    dp.compute(energy, force, virial, xyz, deeppot_atype(), cell);
    return energy;
  };
  check_derivatives(coord, box, evaluate, tolerance);
  box[1] -= 0.4;
  box[2] += 0.5;
  box[4] += 0.2;
  box[3] -= 0.3;
  box[6] -= 0.7;
  box[7] += 0.6;
  check_derivatives(coord, box, evaluate, tolerance);
}

// A single configuration supplies both the C++ SDK and the C header wrapper.
// Frame and atomic parameters are independent of the coordinate precision.
template <typename T>
struct Frame {
  std::vector<T> coord = cast_values<T>(deeppot_coord());
  std::vector<int> types = deeppot_atype();
  std::vector<T> box = cast_values<T>(deeppot_box());
  std::vector<T> fparam, aparam;

  template <typename Model, typename... Condition>
  void check(Model& dp,
             const DeepPotRef& ref,
             double tol,
             bool atomic,
             const Condition&... charge_spin) const {
    double energy;
    std::vector<T> force, virial, sites, tensors;
    if (atomic) {
      dp.compute(energy, force, virial, sites, tensors, coord, types, box,
                 fparam, aparam, charge_spin...);
      expect_atomic_reference(energy, force, virial, sites, tensors, ref, tol);
    } else {
      dp.compute(energy, force, virial, coord, types, box, fparam, aparam,
                 charge_spin...);
      expect_reference(energy, force, virial, ref, tol);
    }
  }

  template <typename List, typename Model, typename... Condition>
  void check_external(Model& dp,
                      const DeepPotRef& ref,
                      double tol,
                      float cutoff,
                      bool set_mapping,
                      bool atomic,
                      const Condition&... charge_spin) const {
    SCOPED_TRACE(cutoff);
    SCOPED_TRACE(set_mapping ? "owner mapping" : "no owner mapping");
    SCOPED_TRACE(atomic ? "atomic" : "totals");
    PeriodicNeighbors<T> input(coord, types, box, cutoff);
    NeighborRows rows(std::move(input.neighbors));
    auto list = rows.view<List>(set_mapping ? input.mapping.data() : nullptr);
    const int nloc = input.nloc, nall = input.nall;
    for (int ago : {0, 1}) {
      SCOPED_TRACE(ago);
      double energy;
      std::vector<T> force, virial, sites, tensors, f, v;
      if (atomic) {
        dp.compute(energy, force, virial, sites, tensors, input.coord,
                   input.types, box, nall - nloc, list, ago, fparam, aparam,
                   charge_spin...);
        ASSERT_EQ(sites.size(), static_cast<size_t>(nall));
        ASSERT_EQ(tensors.size(), static_cast<size_t>(nall * 9));
        for (int ghost = nloc; ghost < nall; ++ghost) {
          EXPECT_EQ(sites[ghost], 0) << "ghost atom " << ghost;
        }
        sites.resize(nloc);
        _fold_back(v, tensors, input.mapping, nloc, nall, 9);
      } else {
        dp.compute(energy, force, virial, input.coord, input.types, box,
                   nall - nloc, list, ago, fparam, aparam, charge_spin...);
      }
      ASSERT_EQ(force.size(), static_cast<size_t>(nall * 3));
      _fold_back(f, force, input.mapping, nloc, nall, 3);
      if (atomic) {
        expect_atomic_reference(energy, f, virial, sites, v, ref, tol);
      } else {
        expect_reference(energy, f, virial, ref, tol);
      }
    }
  }
};

template <typename List, typename T, typename Model>
void check_periodic(Model& dp,
                    const Frame<T>& frame,
                    const DeepPotRef& ref,
                    double tol,
                    std::initializer_list<bool> mappings) {
  for (bool atomic : {false, true}) {
    frame.check(dp, ref, tol, atomic);
    for (bool mapped : mappings) {
      frame.template check_external<List>(dp, ref, tol, dp.cutoff(), mapped,
                                          atomic);
    }
  }

  // Unselected atoms have input slots but no contribution to any output.
  auto filtered = frame;
  filtered.coord.insert(filtered.coord.begin(), frame.coord.begin(),
                        frame.coord.begin() + 6);
  filtered.types.insert(filtered.types.begin(), 2, 2);
  if (!frame.aparam.empty()) {
    filtered.aparam.insert(filtered.aparam.begin(), 2, 0);
  }
  auto expected = ref;
  expected.atomic_energy.insert(expected.atomic_energy.begin(), 2, 0);
  expected.force.insert(expected.force.begin(), 6, 0);
  expected.atomic_virial.insert(expected.atomic_virial.begin(), 18, 0);
  for (bool mapped : mappings) {
    frame.template check_external<List>(dp, ref, tol, 2 * dp.cutoff(), mapped,
                                        false);
    for (bool atomic : {false, true}) {
      filtered.template check_external<List>(dp, expected, tol, dp.cutoff(),
                                             mapped, atomic);
    }
  }
}

template <typename T>
Frame<T> parameter_frame() {
  Frame<T> frame;
  frame.types = fparam_aparam_atype();
  frame.fparam = cast_values<T>(fparam_value());
  frame.aparam = cast_values<T>(aparam_value());
  return frame;
}

template <typename T>
std::vector<std::pair<Frame<T>, DeepPotRef>> default_frames() {
  ExpectedRef file;
  file.load(DP_TEST_MODELS "/fparam_aparam_default.expected");
  auto stored = parameter_frame<T>();
  stored.fparam.clear();
  auto overridden = stored;
  overridden.fparam = {0.5};
  return {{stored, read_reference(file, "default")},
          {overridden, read_reference(file, "override")}};
}

template <typename T, typename List, typename Model>
void check_sea(Model& dp, double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  Frame<T> frame;
  const auto& ref = sea_deeppot_ref();
  check_finite_difference<T>(dp);
  // Dense non-message-passing models also accept ghosts without an owner map.
  check_periodic<List>(dp, frame, ref, tol, {true, false});
  frame.box.clear();
  for (bool atomic : {false, true}) {
    frame.check(dp, sea_deeppot_no_pbc_ref(), tol, atomic);
  }
}

template <typename T, typename List, typename Model>
void check_fparam(Model& dp, double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  check_periodic<List>(dp, parameter_frame<T>(), fparam_reference(), tol,
                       {true});
}

}  // namespace universal
}  // namespace deepmd_test
