// SPDX-License-Identifier: LGPL-3.0-or-later
// Run the canonical graph cases through the C++ API.
#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "canonical_graph.h"
#include "graph/node_type_summary.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include "DeepPot.h"
#include "DeepSpin.h"
#include "dpa4c_canonical_test_common.h"
#include "model_test_utils.h"
#endif

namespace deepmd_test {
namespace dpa4c_canonical {

TEST(CanonicalNodeTypes, padding_preserves_dispatch_and_ghosts_contribute) {
  const auto dispatch = [](std::vector<long> types) {
    unsigned bitmap[1] = {};
    bool same = true;
    for (long type : types) {
      same &= deepmd::scan_node_type(type, types.front(), bitmap);
    }
    return std::make_pair(same, bitmap[0]);
  };
  EXPECT_EQ(dispatch({1, 1}), std::make_pair(true, 2u));
  EXPECT_EQ(dispatch({1, 1, -1}), dispatch({1, 1}));
  EXPECT_EQ(dispatch({1, 0, -1}), std::make_pair(false, 3u));
}

TEST(CanonicalNodeBucket, reuses_logical_extent_after_large_shrink) {
  deepmd::CanonicalNodeBucket bucket;
  for (const auto& item : std::vector<std::pair<int, int>>{
           {1536, 1536}, {513, 768}, {511, 768}, {513, 768}, {511, 768}}) {
    EXPECT_EQ(bucket.update(item.first, 4096), item.second);
  }
  EXPECT_EQ(bucket.update(511, 600), 512);
  EXPECT_EQ(bucket.update(0, 600), 0);
}

#ifdef DEEPMD_TORCH_HAS_CUDA
using ModelError = deepmd::deepmd_exception;
using PotModel = deepmd::DeepPot;
using SpinModel = deepmd::DeepSpin;

using TestStandaloneCanonical =
    TestInferDpa4cCanonical<Potential<PotModel, ModelError>>;

TEST_F(TestStandaloneCanonical, padding_does_not_contribute) {
  const std::vector<double> box;
  double energy, padded_energy;
  Results live, padded;
  dp.compute(energy, live.force, live.virial, live.atom_energy,
             live.atom_virial, system.coord, system.atype, box);
  system.atype.insert(system.atype.begin(), -1);
  system.coord.insert(system.coord.begin(), {0., 1.5, 1.5});
  for (double x : {0., -20.}) {
    system.coord[0] = x;
    dp.compute(padded_energy, padded.force, padded.virial, padded.atom_energy,
               padded.atom_virial, system.coord, system.atype, box);
    EXPECT_EQ(padded_energy, energy);
    EXPECT_EQ(padded.virial, live.virial);
    check_removed_atom(padded.force, live.force, 3);
    check_removed_atom(padded.atom_energy, live.atom_energy, 1);
    check_removed_atom(padded.atom_virial, live.atom_virial, 9);
  }
}

using Models = ::testing::Types<Potential<PotModel, ModelError>,
                                Spin<SpinModel, ModelError>,
                                Dpa4Potential<PotModel, ModelError>,
                                Dpa4Spin<SpinModel, ModelError>>;
INSTANTIATE_TYPED_TEST_SUITE_P(CXX, TestInferDpa4cCanonical, Models, CaseNames);

using RowModels = ::testing::Types<Potential<PotModel, ModelError>,
                                   Spin<SpinModel, ModelError>>;
INSTANTIATE_TYPED_TEST_SUITE_P(CXX,
                               TestInferDpa4cCanonicalRows,
                               RowModels,
                               CaseNames);

using HaloModels = ::testing::Types<MultiblockPotential<PotModel, ModelError>,
                                    MultiblockSpin<SpinModel, ModelError>>;
INSTANTIATE_TYPED_TEST_SUITE_P(CXX,
                               TestInferDpa4cCanonicalHalo,
                               HaloModels,
                               CaseNames);
#endif

}  // namespace dpa4c_canonical
}  // namespace deepmd_test
