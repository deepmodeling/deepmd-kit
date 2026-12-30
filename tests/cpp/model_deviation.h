// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "deeppot_universal_test_common.h"

namespace deepmd_test {

template <typename T>
void check_values(const std::vector<T>& actual,
                  const std::vector<T>& expected,
                  double tolerance) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_LT(std::abs(actual[i] - expected[i]), tolerance) << "index " << i;
  }
}

// All rows refer to the same two members in the same order. A standalone
// member supplies the reference for each public ensemble overload.
template <typename T>
struct PairOutput {
  std::vector<double> energy;
  std::vector<std::vector<T>> forces, virials, sites, tensors;
  std::vector<T> force_deviation;

  template <bool Spin = false,
            typename Potential,
            typename Ensemble,
            typename... Inputs>
  void check(Potential (&members)[2],
             Ensemble& ensemble,
             double tolerance,
             const std::vector<T>& coord,
             const Inputs&... inputs) {
    for (bool atomic : {false, true}) {
      SCOPED_TRACE(atomic ? "atomic" : "totals");
      const auto evaluate = [&](auto& model, auto& e, auto& f, auto& fm,
                                auto& v, auto& ae, auto& av) {
        if constexpr (Spin) {
          if (atomic) {
            model.compute(e, f, fm, v, ae, av, coord, inputs...);
          } else {
            model.compute(e, f, fm, v, coord, inputs...);
          }
        } else if (atomic) {
          model.compute(e, f, v, ae, av, coord, inputs...);
        } else {
          model.compute(e, f, v, coord, inputs...);
        }
      };
      if (atomic) {
        // Missing copies must remain distinguishable from physical zeros.
        tensors.assign(2, std::vector<T>(3 * coord.size(),
                                         std::numeric_limits<T>::quiet_NaN()));
      }
      std::vector<std::vector<T>> magnetic;
      evaluate(ensemble, energy, forces, magnetic, virials, sites, tensors);
      ASSERT_EQ(energy.size(), 2u);
      ASSERT_EQ(forces.size(), 2u);
      ASSERT_EQ(virials.size(), 2u);
      if constexpr (Spin) {
        ASSERT_EQ(magnetic.size(), 2u);
        ASSERT_GT(std::abs(energy[0] - energy[1]), 1e-4);
      }
      if (atomic) {
        ASSERT_EQ(sites.size(), 2u);
        ASSERT_EQ(tensors.size(), 2u);
      }
      for (int i = 0; i < 2; ++i) {
        SCOPED_TRACE(i);
        double e;
        std::vector<T> f, fm, v, ae, av;
        evaluate(members[i], e, f, fm, v, ae, av);
        EXPECT_LT(std::abs(energy[i] - e), tolerance);
        check_values(forces[i], f, tolerance);
        check_values(virials[i], v, tolerance);
        if constexpr (Spin) {
          check_values(magnetic[i], fm, tolerance);
        }
        if (atomic) {
          check_values(sites[i], ae, tolerance);
          check_values(tensors[i], av, tolerance);
        }
      }
    }
  }

  template <typename Ensemble>
  void check_statistics(Ensemble& ensemble,
                        const PairOutput& standalone,
                        int nloc,
                        const std::vector<int>& mapping,
                        double tolerance) {
    const int nall = static_cast<int>(mapping.size());
    std::vector<std::vector<T>> folded(2);
    for (int i = 0; i < 2; ++i) {
      ASSERT_EQ(forces[i].size(), 3u * nall);
      ASSERT_EQ(sites[i].size(), static_cast<std::size_t>(nall));
      ASSERT_EQ(tensors[i].size(), 9u * nall);
      std::vector<T> atomic_virial;
      _fold_back(folded[i], forces[i], mapping, nloc, nall, 3);
      _fold_back(atomic_virial, tensors[i], mapping, nloc, nall, 9);
      sites[i].resize(nloc);
      check_values(folded[i], standalone.forces[i], tolerance);
      check_values(atomic_virial, standalone.tensors[i], tolerance);
      check_values(sites[i], standalone.sites[i], tolerance);
    }
    std::vector<T> average;
    ensemble.compute_avg(average, folded);
    ensemble.compute_std_f(force_deviation, average, folded);
    const T offset = 0.2;
    auto relative = force_deviation;
    ensemble.compute_relative_std_f(relative, average, offset);
    ASSERT_EQ(force_deviation.size(), static_cast<std::size_t>(nloc));
    ASSERT_EQ(relative.size(), static_cast<std::size_t>(nloc));

    // For two equally weighted models the population deviation is half
    // the distance between their force vectors, evaluated after ghost folding.
    for (int atom = 0; atom < nloc; ++atom) {
      double distance2 = 0, norm2 = 0;
      for (int k = 3 * atom; k < 3 * atom + 3; ++k) {
        const double a = folded[0][k], b = folded[1][k];
        distance2 += (a - b) * (a - b);
        norm2 += (a + b) * (a + b) / 4;
      }
      const double expected = std::sqrt(distance2) / 2;
      EXPECT_LT(std::abs(force_deviation[atom] - expected), tolerance);
      EXPECT_LT(
          std::abs(relative[atom] - expected / (std::sqrt(norm2) + offset)),
          tolerance);
    }
  }
};

template <typename Potential, typename Ensemble>
void check_members(Potential (&members)[2], Ensemble& ensemble) {
  for (auto& member : members) {
    EXPECT_EQ(ensemble.cutoff(), member.cutoff());
    EXPECT_EQ(ensemble.numb_types(), member.numb_types());
    EXPECT_EQ(ensemble.dim_fparam(), member.dim_fparam());
    EXPECT_EQ(ensemble.dim_aparam(), member.dim_aparam());
  }
}

template <typename List, typename T, typename Potential, typename Ensemble>
void check_pair(Potential (&members)[2],
                Ensemble& ensemble,
                const universal::Frame<T>& frame,
                PairOutput<T>& output,
                double tolerance) {
  check_members(members, ensemble);
  PairOutput<T> standalone;
  ASSERT_NO_FATAL_FAILURE(standalone.check(members, ensemble, tolerance,
                                           frame.coord, frame.types, frame.box,
                                           frame.fparam, frame.aparam));
  std::vector<T> extended;
  std::vector<int> types, mapping;
  std::vector<std::vector<int>> rows;
  _build_nlist(rows, extended, types, mapping, frame.coord, frame.types,
               frame.box, ensemble.cutoff());
  const int nloc = static_cast<int>(frame.types.size());
  const int nghost = static_cast<int>(types.size()) - nloc;
  std::vector<int> centers(nloc), counts(nloc);
  std::vector<int*> neighbors(nloc);
  List list(nloc, centers.data(), counts.data(), neighbors.data());
  convert_nlist(list, rows);
  SCOPED_TRACE("external neighbor list");
  ASSERT_NO_FATAL_FAILURE(output.check(members, ensemble, tolerance, extended,
                                       types, frame.box, nghost, list, 0,
                                       frame.fparam, frame.aparam));
  output.check_statistics(ensemble, standalone, nloc, mapping, tolerance);
}

template <typename T>
universal::Frame<T> parameter_frame() {
  universal::Frame<T> frame;
  frame.types = fparam_aparam_atype();
  frame.fparam = universal::cast_values<T>(fparam_value());
  frame.aparam = universal::cast_values<T>(aparam_value());
  return frame;
}

template <typename T, typename Potential, typename Ensemble>
void check_spin_pair(Potential (&members)[2],
                     Ensemble& ensemble,
                     double tolerance) {
  const universal::Frame<T> frame;
  const std::vector<T> spin = {0.13, 0.02, 0.03, 0., 0., 0., 0., 0., 0.,
                               0.14, 0.10, 0.12, 0., 0., 0., 0., 0., 0.};
  PairOutput<T> output;
  output.template check<true>(members, ensemble, tolerance, frame.coord, spin,
                              frame.types, frame.box);
}

template <typename Potential, typename Ensemble>
void check_spin_ensemble(double double_tolerance, double float_tolerance) {
  const std::vector<std::string> paths = {
      DP_TEST_MODELS "/deeppot_dpa_spin_md0.pt2",
      DP_TEST_MODELS "/deeppot_dpa_spin_md1.pt2"};
  Potential members[2] = {Potential(paths[0]), Potential(paths[1])};
  Ensemble ensemble(paths);
  check_members(members, ensemble);
  check_spin_pair<double>(members, ensemble, double_tolerance);
  check_spin_pair<float>(members, ensemble, float_tolerance);
}

}  // namespace deepmd_test
