// SPDX-License-Identifier: LGPL-3.0-or-later
// Run the canonical graph cases through the C API wrappers.
#ifdef DEEPMD_TORCH_HAS_CUDA
#include <gtest/gtest.h>

#include "deepmd.hpp"
#include "dpa4c_canonical_test_common.h"

namespace deepmd_test {
namespace dpa4c_canonical {

using ModelError = deepmd::hpp::deepmd_exception;
using PotModel = deepmd::hpp::DeepPot;
using SpinModel = deepmd::hpp::DeepSpin;

using Models = ::testing::Types<Potential<PotModel, ModelError>,
                                Spin<SpinModel, ModelError>,
                                Dpa4Potential<PotModel, ModelError>,
                                Dpa4Spin<SpinModel, ModelError>>;
INSTANTIATE_TYPED_TEST_SUITE_P(C, TestInferDpa4cCanonical, Models, CaseNames);

using RowModels = ::testing::Types<Potential<PotModel, ModelError>,
                                   Spin<SpinModel, ModelError>>;
INSTANTIATE_TYPED_TEST_SUITE_P(C,
                               TestInferDpa4cCanonicalRows,
                               RowModels,
                               CaseNames);

using HaloModels = ::testing::Types<MultiblockPotential<PotModel, ModelError>,
                                    MultiblockSpin<SpinModel, ModelError>>;
INSTANTIATE_TYPED_TEST_SUITE_P(C,
                               TestInferDpa4cCanonicalHalo,
                               HaloModels,
                               CaseNames);

}  // namespace dpa4c_canonical
}  // namespace deepmd_test
#endif
