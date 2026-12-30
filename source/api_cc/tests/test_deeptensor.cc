// SPDX-License-Identifier: LGPL-3.0-or-later
#include <limits>

#include "DeepTensor.h"
#include "deeptensor_test_common.h"

template <typename T>
class TestDeepTensor : public testing::Test {};

TYPED_TEST_SUITE(TestDeepTensor, ValueTypes);

TYPED_TEST(TestDeepTensor, PeriodicTensors) {
  for (const auto* task : {"dipole", "polar"}) {
    SCOPED_TRACE(task);
    deepmd_test::tensor::check_model<TypeParam, deepmd::DeepTensor,
                                     deepmd::InputNlist,
                                     deepmd::deepmd_exception>(task);
  }
}

TYPED_TEST(TestDeepTensor, PhysicalCoordinates) {
  using T = TypeParam;
  const T nan = std::numeric_limits<T>::quiet_NaN();
  deepmd::DeepTensor model("../../tests/infer/deeptensor_dipole.pt2");
  std::vector<T> tensor, coord{0, 0, 0, 1, 0, 0};
  std::vector<int> types{0, 1};
  std::vector<T> cell{8, 0, 0, 0, 8, 0, 0, 8, 0};
  for (T height : {T{0}, nan}) {
    cell.back() = height;
    EXPECT_THROW(model.compute(tensor, coord, types, cell),
                 deepmd::deepmd_exception);
  }

  // The grid has 2048 cells on each axis and exceeds the flat index range.
  const T side = T{2048} * model.cutoff() + 1;
  cell = {side, 0, 0, 0, side, 0, 0, 0, side};
  EXPECT_THROW(model.compute(tensor, coord, types, cell),
               deepmd::deepmd_exception);

  coord.back() = nan;
  const deepmd::InputNlist list;
  EXPECT_THROW(model.compute(tensor, coord, types, {}),
               deepmd::deepmd_exception);
  EXPECT_THROW(model.compute(tensor, coord, types, {}, 1, list),
               deepmd::deepmd_exception);

  // Neither padding nor an unmapped external type has a physical position.
  types.back() = -1;
  model.compute(tensor, coord, types, {});
  EXPECT_EQ(tensor, std::vector<T>(6, 0));
  types.back() = model.numb_types();
  model.compute(tensor, coord, types, {}, 1, list);
  EXPECT_EQ(tensor, std::vector<T>(6, 0));
}
