// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <random>

#include "test_utils.h"

template <typename VALUETYPE>
void check_filtered_totals(double energy,
                           const std::vector<VALUETYPE>& virial,
                           double live_energy,
                           const std::vector<VALUETYPE>& live_virial) {
  EXPECT_NEAR(energy, live_energy, EPSILON);
  ASSERT_EQ(virial.size(), 9u);
  ASSERT_EQ(live_virial.size(), 9u);
  for (std::size_t i = 0; i < virial.size(); ++i) {
    EXPECT_NEAR(virial[i], live_virial[i], EPSILON);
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
    EXPECT_NEAR(rows[i + width], live[i], EPSILON);
  }
}

// Reuse the external-list outputs after dropping the first atom. The
// standalone calculation on the retained cluster supplies every live row.
template <typename Model, typename T>
void check_filtered_spin_rows(Model& model,
                              const std::vector<T>& coord,
                              const std::vector<T>& spin,
                              std::vector<int> types,
                              const deepmd::InputNlist& list,
                              std::vector<T>& force,
                              std::vector<T>& magnetic,
                              std::vector<T>& energy,
                              std::vector<T>& virial) {
  double total, live_total;
  std::vector<T> cell_virial, live_virial, f, m, e, v;
  const std::vector<T> box;
  types.front() = -1;
  model.compute(total, force, magnetic, cell_virial, energy, virial, coord,
                spin, types, box, 0, list, 1);
  model.compute(live_total, f, m, live_virial, e, v,
                std::vector<T>(coord.begin() + 3, coord.end()),
                std::vector<T>(spin.begin() + 3, spin.end()),
                std::vector<int>(types.begin() + 1, types.end()), box);
  check_filtered_totals(total, cell_virial, live_total, live_virial);
  check_removed_atom(force, f, 3);
  check_removed_atom(magnetic, m, 3);
  check_removed_atom(energy, e, 1);
  check_removed_atom(virial, v, 9);
}

/**
 * @brief Pad each atom's neighbor list with -1 entries and shuffle.
 *
 * Mimics the Python test_oversized_nlist approach: append n_extra
 * padding entries (-1) to each row, then apply a deterministic
 * permutation so that real neighbors are no longer at the front.
 * This exercises the model's internal distance-sort + truncation.
 */
inline void _pad_shuffle_nlist(std::vector<std::vector<int>>& nlist_out,
                               const std::vector<std::vector<int>>& nlist_in,
                               int n_extra,
                               unsigned int seed = 42) {
  nlist_out.resize(nlist_in.size());
  for (size_t ii = 0; ii < nlist_in.size(); ++ii) {
    // copy original + pad with -1
    nlist_out[ii] = nlist_in[ii];
    for (int jj = 0; jj < n_extra; ++jj) {
      nlist_out[ii].push_back(-1);
    }
    // deterministic shuffle (std::minstd_rand for reproducibility)
    std::minstd_rand rng(seed + static_cast<unsigned int>(ii));
    for (size_t jj = nlist_out[ii].size() - 1; jj > 0; --jj) {
      size_t kk = rng() % (jj + 1);
      std::swap(nlist_out[ii][jj], nlist_out[ii][kk]);
    }
  }
}
