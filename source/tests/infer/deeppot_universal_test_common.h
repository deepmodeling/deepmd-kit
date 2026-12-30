// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <numeric>
#include <string>
#include <vector>

#include "deeppot_universal_data.h"
#include "expected_ref.h"
#include "test_utils.h"

namespace deepmd_test {
namespace universal {

inline DeepPotRef read_reference(const ExpectedRef& file,
                                 const std::string& section) {
  DeepPotRef ref;
  ref.atomic_energy = file.get(section, "expected_e");
  ref.force = file.get(section, "expected_f");
  ref.atomic_virial = file.get(section, "expected_v");
  return ref;
}

inline DeepPotRef fparam_reference() {
  ExpectedRef file;
  file.load("../../tests/infer/fparam_aparam.expected");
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
  const int natoms = static_cast<int>(ref.atomic_energy.size());
  const std::vector<double> expected_virial = total_virial(ref);

  ASSERT_EQ(force.size(), static_cast<size_t>(natoms * 3));
  ASSERT_EQ(virial.size(), 9U);
  ASSERT_EQ(ref.force.size(), static_cast<size_t>(natoms * 3));
  ASSERT_EQ(ref.atomic_virial.size(), static_cast<size_t>(natoms * 9));

  EXPECT_NEAR(energy, total_energy(ref), tol);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_NEAR(force[ii], ref.force[ii], tol);
  }
  for (size_t ii = 0; ii < 9; ++ii) {
    EXPECT_NEAR(virial[ii], expected_virial[ii], tol);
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

  expect_reference(energy, force, virial, ref, tol);
  ASSERT_EQ(atomic_energy.size(), static_cast<size_t>(natoms));
  ASSERT_EQ(atomic_virial.size(), static_cast<size_t>(natoms * 9));

  for (int ii = 0; ii < natoms; ++ii) {
    EXPECT_NEAR(atomic_energy[ii], ref.atomic_energy[ii], tol);
  }
  for (int ii = 0; ii < natoms * 9; ++ii) {
    EXPECT_NEAR(atomic_virial[ii], ref.atomic_virial[ii], tol);
  }
}

template <typename ValueType, typename Potential>
void check_finite_difference(Potential& dp, const double level = -1.0) {
  class Model : public EnergyModelTest<ValueType> {
    Potential& dp_;
    const std::vector<int> atype_;

   public:
    Model(Potential& dp, const std::vector<int>& atype, double level)
        : dp_(dp), atype_(atype) {
      if (level > 0.0) {
        this->level = level;
      }
    }

    void compute(double& energy,
                 std::vector<ValueType>& force,
                 std::vector<ValueType>& virial,
                 const std::vector<ValueType>& coord,
                 const std::vector<ValueType>& box) override {
      dp_.compute(energy, force, virial, coord, atype_, box);
    }
  };

  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  const std::vector<int> atype = deepmd_test::deeppot_atype();
  std::vector<ValueType> box(deepmd_test::deeppot_box().begin(),
                             deepmd_test::deeppot_box().end());
  Model model(dp, atype, level);
  model.test_f(coord, box);
  model.test_v(coord, box);
  box[1] -= 0.4;
  box[2] += 0.5;
  box[4] += 0.2;
  box[3] -= 0.3;
  box[6] -= 0.7;
  box[7] += 0.6;
  model.test_f(coord, box);
  model.test_v(coord, box);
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
    std::vector<T> extended;
    std::vector<int> extended_types, mapping;
    std::vector<std::vector<int>> rows;
    const int nloc = types.size();
    if (box.empty()) {
      extended = coord;
      extended_types = types;
      mapping.resize(nloc);
      std::iota(mapping.begin(), mapping.end(), 0);
      rows.resize(nloc);
      for (int i = 0; i < nloc; ++i) {
        for (int j = 0; j < nloc; ++j) {
          if (j != i) {
            rows[i].push_back(j);
          }
        }
      }
    } else {
      _build_nlist(rows, extended, extended_types, mapping, coord, types, box,
                   cutoff);
    }
    const int nall = extended_types.size();
    std::vector<int> ilist(nloc), counts(nloc);
    std::vector<int*> neighbors(nloc);
    List list(nloc, ilist.data(), counts.data(), neighbors.data());
    convert_nlist(list, rows);
    if (set_mapping) {
      list.set_mapping(mapping.data());
    }
    for (int ago : {0, 1}) {
      SCOPED_TRACE(ago);
      double energy;
      std::vector<T> force, virial, sites, tensors, f, e, v;
      if (atomic) {
        dp.compute(energy, force, virial, sites, tensors, extended,
                   extended_types, box, nall - nloc, list, ago, fparam, aparam,
                   charge_spin...);
        ASSERT_EQ(sites.size(), static_cast<size_t>(nall));
        ASSERT_EQ(tensors.size(), static_cast<size_t>(nall * 9));
        _fold_back(e, sites, mapping, nloc, nall, 1);
        _fold_back(v, tensors, mapping, nloc, nall, 9);
      } else {
        dp.compute(energy, force, virial, extended, extended_types, box,
                   nall - nloc, list, ago, fparam, aparam, charge_spin...);
      }
      ASSERT_EQ(force.size(), static_cast<size_t>(nall * 3));
      _fold_back(f, force, mapping, nloc, nall, 3);
      if (atomic) {
        expect_atomic_reference(energy, f, virial, e, v, ref, tol);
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
                    bool set_mapping) {
  for (bool atomic : {false, true}) {
    frame.check(dp, ref, tol, atomic);
    frame.template check_external<List>(dp, ref, tol, dp.cutoff(), set_mapping,
                                        atomic);
  }
  frame.template check_external<List>(dp, ref, tol, 2 * dp.cutoff(),
                                      set_mapping, false);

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
  for (bool atomic : {false, true}) {
    filtered.template check_external<List>(dp, expected, tol, dp.cutoff(),
                                           set_mapping, atomic);
  }
}

template <typename T, typename List, typename Model>
void check_sea(Model& dp, double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  Frame<T> frame;
  const auto& ref = sea_deeppot_ref();
  check_finite_difference<T>(dp);
  check_periodic<List>(dp, frame, ref, tol, true);
  // Dense non-message-passing models also accept ghosts without an owner map.
  check_periodic<List>(dp, frame, ref, tol, false);
  frame.box.clear();
  for (bool atomic : {false, true}) {
    frame.check(dp, sea_deeppot_no_pbc_ref(), tol, atomic);
  }
}

template <typename T, typename List, typename Model>
void check_fparam(Model& dp, double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  Frame<T> frame;
  frame.types = fparam_aparam_atype();
  frame.fparam = cast_values<T>(fparam_value());
  frame.aparam = cast_values<T>(aparam_value());
  check_periodic<List>(dp, frame, fparam_reference(), tol, true);
}

}  // namespace universal
}  // namespace deepmd_test
