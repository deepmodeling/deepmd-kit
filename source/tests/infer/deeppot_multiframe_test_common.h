// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "deeppot_universal_test_common.h"
#include "test_utils.h"

namespace deepmd_test {
namespace multiframe {

template <typename T>
std::vector<T> join(std::vector<T> first, const std::vector<T>& second) {
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

template <typename VALUETYPE>
struct Results {
  std::vector<double> energy;
  std::vector<VALUETYPE> force, virial, atom_energy, atom_virial;

  void check(const DeepPotRef& first,
             const DeepPotRef& second,
             bool atomic) const {
    ASSERT_EQ(first.atomic_energy.size(), second.atomic_energy.size());
    for (const auto* ref : {&first, &second}) {
      ASSERT_EQ(ref->force.size(), 3 * ref->atomic_energy.size());
      ASSERT_EQ(ref->atomic_virial.size(), 9 * ref->atomic_energy.size());
    }
    const auto compare = [](const char* field, const auto& actual,
                            const std::vector<double>& expected) {
      SCOPED_TRACE(field);
      ASSERT_EQ(actual.size(), expected.size());
      for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_LT(std::abs(actual[i] - expected[i]), EPSILON) << "index " << i;
      }
    };
    compare("energy", energy, {total_energy(first), total_energy(second)});
    compare("force", force, join(first.force, second.force));
    compare("virial", virial, join(total_virial(first), total_virial(second)));
    if (atomic) {
      compare("atom_energy", atom_energy,
              join(first.atomic_energy, second.atomic_energy));
      compare("atom_virial", atom_virial,
              join(first.atomic_virial, second.atomic_virial));
    }
  }
};

// The first frame uses the independent model reference. Keeping the geometry
// fixed isolates the two parameter strides in the single-frame comparison.
template <typename T>
struct ParameterBatch {
  std::vector<T> fparam = universal::cast_values<T>(fparam_value());
  std::vector<T> aparam = universal::cast_values<T>(aparam_value());
  DeepPotRef first, second;

  template <typename Model>
  ParameterBatch(Model& dp,
                 const DeepPotRef& ref,
                 bool shared_fparam,
                 bool shared_aparam)
      : first(ref), second(ref) {
    if (shared_fparam && shared_aparam) {
      return;
    }
    const std::vector<double> frame =
        shared_fparam ? fparam_value() : std::vector<double>{0.5};
    const std::vector<double> sites =
        shared_aparam ? aparam_value()
                      : std::vector<double>{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    if (!shared_fparam) {
      fparam.insert(fparam.end(), frame.begin(), frame.end());
    }
    if (!shared_aparam) {
      aparam.insert(aparam.end(), sites.begin(), sites.end());
    }
    double energy;
    std::vector<double> virial;
    dp.compute(energy, second.force, virial, second.atomic_energy,
               second.atomic_virial, deeppot_coord(), fparam_aparam_atype(),
               deeppot_box(), frame, sites);
    EXPECT_GT(std::abs(energy - total_energy(first)), 1e-4);
  }
};

template <typename T, typename Model>
void check_standalone(Model& dp, const ParameterBatch<T>& batch) {
  const auto xyz = universal::cast_values<T>(deeppot_coord());
  const auto cell = universal::cast_values<T>(deeppot_box());
  const auto coord = join(xyz, xyz);
  const auto box = join(cell, cell);
  const auto& types = fparam_aparam_atype();
  Results<T> totals, atomic;
  dp.compute(totals.energy, totals.force, totals.virial, coord, types, box,
             batch.fparam, batch.aparam);
  totals.check(batch.first, batch.second, false);
  dp.compute(atomic.energy, atomic.force, atomic.virial, atomic.atom_energy,
             atomic.atom_virial, coord, types, box, batch.fparam, batch.aparam);
  atomic.check(batch.first, batch.second, true);
}

// TensorFlow accepts a batch with a common external neighbor list. Ghost
// contributions are folded independently for each frame and output field.
template <typename InputNlist, typename T, typename Model>
void check_external(Model& dp,
                    ParameterBatch<T> batch,
                    float cutoff,
                    bool exclude_types) {
  SCOPED_TRACE(cutoff);
  SCOPED_TRACE(exclude_types ? "excluded types" : "all types");
  auto xyz = universal::cast_values<T>(deeppot_coord());
  auto types = fparam_aparam_atype();
  const auto cell = universal::cast_values<T>(deeppot_box());
  if (exclude_types) {
    // Excluded atoms have parameter slots but no energy, force or virial.
    const bool shared = batch.aparam.size() == types.size();
    types.insert(types.begin(), 2, 2);
    xyz.insert(xyz.begin(), {12.83, 2.56, 0., 0., 0., 0.});
    batch.aparam.insert(batch.aparam.begin(), 2, 0);
    if (!shared) {
      batch.aparam.insert(batch.aparam.begin() + types.size(), 2, 0);
    }
    for (auto* ref : {&batch.first, &batch.second}) {
      ref->atomic_energy.insert(ref->atomic_energy.begin(), 2, 0);
      ref->force.insert(ref->force.begin(), 6, 0);
      ref->atomic_virial.insert(ref->atomic_virial.begin(), 18, 0);
    }
  }

  std::vector<T> extended;
  std::vector<int> extended_types, mapping;
  std::vector<std::vector<int>> rows;
  _build_nlist(rows, extended, extended_types, mapping, xyz, types, cell,
               cutoff);
  const int nloc = types.size();
  const int nall = extended_types.size();
  std::vector<int> ilist(nloc), counts(nloc);
  std::vector<int*> neighbors(nloc);
  InputNlist list(nloc, ilist.data(), counts.data(), neighbors.data());
  convert_nlist(list, rows);
  const auto coord = join(extended, extended);
  const auto box = join(cell, cell);
  const auto fold = [&](std::vector<T>& values, int width) {
    ASSERT_EQ(values.size(), 2 * extended_types.size() * width);
    std::vector<T> local;
    _fold_back(local, values, mapping, nloc, nall, width, 2);
    values.swap(local);
  };

  for (bool atomic : {false, true}) {
    SCOPED_TRACE(atomic ? "atomic" : "totals");
    for (int ago : {0, 1}) {
      SCOPED_TRACE(ago);
      Results<T> out;
      if (atomic) {
        dp.compute(out.energy, out.force, out.virial, out.atom_energy,
                   out.atom_virial, coord, extended_types, box, nall - nloc,
                   list, ago, batch.fparam, batch.aparam);
        fold(out.atom_energy, 1);
        fold(out.atom_virial, 9);
      } else {
        dp.compute(out.energy, out.force, out.virial, coord, extended_types,
                   box, nall - nloc, list, ago, batch.fparam, batch.aparam);
      }
      fold(out.force, 3);
      out.check(batch.first, batch.second, atomic);
    }
  }
}

template <typename T, typename InputNlist, typename Model>
void check_tensorflow(Model& dp) {
  for (bool shared : {false, true}) {
    SCOPED_TRACE(shared ? "shared parameters" : "per-frame parameters");
    const ParameterBatch<T> batch(dp, tf_fparam_aparam_ref(), shared, shared);
    check_standalone(dp, batch);
    check_external<InputNlist>(dp, batch, dp.cutoff(), false);
    check_external<InputNlist>(dp, batch, 2 * dp.cutoff(), false);
    check_external<InputNlist>(dp, batch, dp.cutoff(), true);
  }
}

}  // namespace multiframe
}  // namespace deepmd_test
