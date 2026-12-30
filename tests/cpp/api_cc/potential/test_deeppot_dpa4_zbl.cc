// SPDX-License-Identifier: LGPL-3.0-or-later
// The learned DPA4 potential and the short-range ZBL term both contribute
// to the interaction of a Ni-Ni pair at 0.9 angstrom.
#include <gtest/gtest.h>

#include <numeric>
#include <string>
#include <vector>

#include "DeepPot.h"
#include "expected_ref.h"
#include "model_test_utils.h"

template <typename T>
class TestInferDeepPotDpa4Zbl : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotDpa4Zbl, ValueTypes);

TYPED_TEST(TestInferDeepPotDpa4Zbl, Inference) {
  using namespace deepmd_test;
  using T = TypeParam;
  deepmd::DeepPot dp(DP_TEST_MODELS "/deeppot_dpa4_zbl_graph.pt2");
  std::string type_map;
  dp.get_type_map(type_map);
  EXPECT_EQ(type_map, "Ni O");
  ExpectedRef file;
  file.load(DP_TEST_MODELS "/deeppot_dpa4_zbl_graph.expected");
  const auto coord = file.get<T>("system", "coord");
  const auto types = file.get<int>("system", "atype");
  const auto box = file.get<T>("system", "box");
  const auto tol = zbl_tolerance<T>;
  const auto check = [&](const char* section, const std::vector<T>& cell,
                         bool atomic, const auto&... list) {
    SCOPED_TRACE(section);
    const auto energies = file.get<T>(section, "expected_e");
    ASSERT_EQ(energies.size(), types.size());
    const double total = std::accumulate(energies.begin(), energies.end(), 0.);
    double energy;
    std::vector<T> force, virial, sites, tensors;
    if (atomic) {
      dp.compute(energy, force, virial, sites, tensors, coord, types, cell,
                 list...);
      compare_field("atomic energy", sites, energies, tol);
      compare_field("atomic virial", tensors,
                    file.get<T>(section, "expected_atom_v"), tol);
    } else {
      dp.compute(energy, force, virial, coord, types, cell, list...);
    }
    EXPECT_LT(std::abs(energy - total), tol(total));
    compare_field("force", force, file.get<T>(section, "expected_f"), tol);
    compare_field("virial", virial, file.get<T>(section, "expected_tot_v"),
                  tol);
  };
  check("pbc", box, false);
  check("pbc", box, true);
  NeighborRows rows(full_neighbors(types.size()));
  auto list = rows.view();
  check("nopbc", {}, false, 0, list, 0);
}
