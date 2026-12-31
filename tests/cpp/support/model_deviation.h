// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "spin_reference.h"

namespace deepmd_test {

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
        energy.clear();
        forces.clear();
        virials.clear();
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
        compare_field("force", forces[i], f, {tolerance});
        compare_field("virial", virials[i], v, {tolerance});
        if constexpr (Spin) {
          compare_field("magnetic force", magnetic[i], fm, {tolerance});
        }
        if (atomic) {
          compare_field("atomic energy", sites[i], ae, {tolerance});
          compare_field("atomic virial", tensors[i], av, {tolerance});
        }
      }
    }
  }

  void fold_onto_owners(int nloc, const std::vector<int>& mapping) {
    const int nall = static_cast<int>(mapping.size());
    ASSERT_LE(nloc, nall);
    for (int i = 0; i < 2; ++i) {
      ASSERT_EQ(forces[i].size(), 3u * nall);
      ASSERT_EQ(sites[i].size(), static_cast<std::size_t>(nall));
      ASSERT_EQ(tensors[i].size(), 9u * nall);
      std::vector<T> force, atomic_virial;
      ASSERT_NO_FATAL_FAILURE(
          fold_back(force, forces[i], mapping, nloc, nall, 3));
      ASSERT_NO_FATAL_FAILURE(
          fold_back(atomic_virial, tensors[i], mapping, nloc, nall, 9));
      forces[i] = std::move(force);
      tensors[i] = std::move(atomic_virial);
      for (int ghost = nloc; ghost < nall; ++ghost) {
        EXPECT_EQ(sites[i][ghost], 0) << "ghost atom " << ghost;
      }
      sites[i].resize(nloc);
    }
  }

  template <typename Ensemble>
  void check_statistics(Ensemble& ensemble,
                        const PairOutput& standalone,
                        double tolerance) {
    const int nloc = standalone.sites[0].size();
    for (int i = 0; i < 2; ++i) {
      SCOPED_TRACE(i);
      compare_field("force", forces[i], standalone.forces[i], {tolerance});
      compare_field("atomic virial", tensors[i], standalone.tensors[i],
                    {tolerance});
      compare_field("atomic energy", sites[i], standalone.sites[i],
                    {tolerance});
    }
    std::vector<T> average;
    ensemble.compute_avg(average, forces);
    ensemble.compute_std_f(force_deviation, average, forces);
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
        const double a = forces[0][k], b = forces[1][k];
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
  EXPECT_EQ(ensemble.cutoff(),
            std::max(members[0].cutoff(), members[1].cutoff()));
  for (auto& member : members) {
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
  PeriodicNeighbors<T> input(frame.coord, frame.types, frame.box,
                             ensemble.cutoff());
  NeighborRows rows(std::move(input.neighbors));
  auto list = rows.view<List>();
  SCOPED_TRACE("external neighbor list");
  ASSERT_NO_FATAL_FAILURE(output.check(
      members, ensemble, tolerance, input.coord, input.types, frame.box,
      input.nall - input.nloc, list, 0, frame.fparam, frame.aparam));
  ASSERT_NO_FATAL_FAILURE(output.fold_onto_owners(input.nloc, input.mapping));
  output.check_statistics(ensemble, standalone, tolerance);
}

template <typename T, typename List, typename Potential, typename Ensemble>
void check_spin_pair(Potential (&members)[2], Ensemble& ensemble) {
  const auto frame = virtual_frame<T>();
  PairOutput<T> output;
  output.template check<true>(members, ensemble, epsilon<T>, frame.coord,
                              frame.spin, frame.types, frame.box);
  NeighborRows rows(full_neighbors(frame.types.size()));
  auto list = rows.view<List>();
  SCOPED_TRACE("external neighbor list");
  output.template check<true>(members, ensemble, epsilon<T>, frame.coord,
                              frame.spin, frame.types, std::vector<T>{}, 0,
                              list, 0);
}

inline constexpr const char* spin_models[] = {
    DP_TEST_MODELS "/deeppot_dpa_spin.pt2",
    DP_TEST_MODELS "/deeppot_dpa_spin_md1.pt2"};

template <typename Potential, typename Ensemble, typename List>
void check_spin_ensemble() {
  const std::vector<std::string> paths = {spin_models[0], spin_models[1]};
  Potential members[2] = {Potential(paths[0]), Potential(paths[1])};
  Ensemble ensemble(paths);
  check_members(members, ensemble);
  check_spin_pair<double, List>(members, ensemble);
  check_spin_pair<float, List>(members, ensemble);
}

}  // namespace deepmd_test
