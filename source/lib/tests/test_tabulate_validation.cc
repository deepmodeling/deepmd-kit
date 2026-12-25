// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "tabulate_validation.h"

namespace {

constexpr int64_t kIntMax = std::numeric_limits<int>::max();
constexpr int64_t kIntMaxPlusOne = kIntMax + 1;

TEST(TestTabulateValidation, CheckedNativeIntExtentBoundaries) {
  int64_t extent = -1;

  EXPECT_TRUE(deepmd::tabulate_checked_native_int_extent({kIntMax}, extent));
  EXPECT_EQ(extent, kIntMax);

  EXPECT_FALSE(
      deepmd::tabulate_checked_native_int_extent({kIntMaxPlusOne}, extent));
  EXPECT_FALSE(deepmd::tabulate_checked_native_int_extent({-1, 4}, extent));

  // Product right below and right at 2^31 with individually valid dimensions.
  EXPECT_TRUE(
      deepmd::tabulate_checked_native_int_extent({1048575, 512, 4}, extent));
  EXPECT_EQ(extent, 2147481600LL);
  EXPECT_FALSE(
      deepmd::tabulate_checked_native_int_extent({1048576, 512, 4}, extent));
  EXPECT_FALSE(
      deepmd::tabulate_checked_native_int_extent({1100000, 512, 4}, extent));

  // A zero dimension produces an empty tensor even when sibling dimensions
  // would otherwise multiply past INT_MAX, while still rejecting dimensions
  // that individually exceed INT_MAX.
  EXPECT_TRUE(
      deepmd::tabulate_checked_native_int_extent({100000, 100000, 0}, extent));
  EXPECT_EQ(extent, 0);
  EXPECT_FALSE(deepmd::tabulate_checked_native_int_extent(
      {kIntMaxPlusOne, 0, 4}, extent));
}

TEST(TestTabulateValidation, RequiredTableElementsMatchesNativeIntRange) {
  int64_t required_elements = 0;
  std::string error;

  // Largest multiple of 6 within INT_MAX: 357913941 * 1 * 6 = 2147483646.
  EXPECT_TRUE(deepmd::tabulate_required_table_elements(
      357913941, 1, required_elements, error));
  EXPECT_EQ(required_elements, 2147483646LL);

  // Next row overflows 32-bit int table indexing: 357913942 * 1 * 6 > INT_MAX.
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_required_table_elements(
      357913942, 1, required_elements, error));
  EXPECT_NE(error.find("32-bit integer range"), std::string::npos);

  // Realistic multi-feature table crossing 2^31 with individually valid dims.
  EXPECT_TRUE(deepmd::tabulate_required_table_elements(
      1000000, 357, required_elements, error));
  EXPECT_EQ(required_elements, 2142000000LL);

  error.clear();
  EXPECT_FALSE(deepmd::tabulate_required_table_elements(
      1000000, 358, required_elements, error));
  EXPECT_NE(error.find("32-bit integer range"), std::string::npos);

  // An individual last_layer_size exceeding INT_MAX keeps its specific message.
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_required_table_elements(
      1, kIntMaxPlusOne, required_elements, error));
  EXPECT_EQ(error,
            "last_layer_size exceeds the supported 32-bit integer range");
}

TEST(TestTabulateValidation, SeAAndSeAttenFlattenedIndexRanges) {
  int64_t neighbor_count = 0;
  int64_t two_embed_elements = 0;
  std::string error;

  // Just under 2^31 for em [1048575, 512, 4] and descriptor [1048575, 4, 128].
  EXPECT_TRUE(deepmd::tabulate_validate_se_a_index_ranges(
      1048575, 512, 4, 128, false, neighbor_count, two_embed_elements, error));
  EXPECT_EQ(neighbor_count, 536870400LL);
  EXPECT_EQ(two_embed_elements, 0);

  // Exact 2^31 boundary and review example (1,100,000 atoms x 512 x 4) fail.
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_a_index_ranges(
      1048576, 512, 4, 128, false, neighbor_count, two_embed_elements, error));
  EXPECT_NE(error.find("em flattened index range"), std::string::npos);

  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_a_index_ranges(
      1100000, 512, 4, 128, false, neighbor_count, two_embed_elements, error));
  EXPECT_NE(error.find("em flattened index range"), std::string::npos);

  // Expanded SE-Attention basis dimension (ndescrpt=25): em overflows earlier.
  EXPECT_TRUE(deepmd::tabulate_validate_se_a_index_ranges(
      167772, 512, 25, 16, false, neighbor_count, two_embed_elements, error));
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_a_index_ranges(
      167773, 512, 25, 16, false, neighbor_count, two_embed_elements, error));
  EXPECT_NE(error.find("em flattened index range"), std::string::npos);

  // SE-Attention two_embed [nloc, nnei, last_layer_size] overflows even when
  // em and descriptor fit in 32-bit int.
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_a_index_ranges(
      1048575, 512, 4, 128, true, neighbor_count, two_embed_elements, error));
  EXPECT_NE(error.find("two_embed flattened index range"), std::string::npos);

  EXPECT_TRUE(deepmd::tabulate_validate_se_a_index_ranges(
      1048575, 512, 4, 3, true, neighbor_count, two_embed_elements, error));
  EXPECT_EQ(two_embed_elements, 1610611200LL);

  // Empty neighbor axis (nnei == 0) is valid when descriptor fits, and still
  // rejects an overflowing descriptor [nloc, ndescrpt, last_layer_size].
  EXPECT_TRUE(deepmd::tabulate_validate_se_a_index_ranges(
      1000000, 0, 4, 128, true, neighbor_count, two_embed_elements, error));
  EXPECT_EQ(neighbor_count, 0);
  EXPECT_EQ(two_embed_elements, 0);

  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_a_index_ranges(
      500000, 0, 4, 1100, false, neighbor_count, two_embed_elements, error));
  EXPECT_NE(error.find("descriptor flattened index range"), std::string::npos);
}

TEST(TestTabulateValidation, SeTAndSeTTebdFlattenedIndexRanges) {
  int64_t em_elements = 0;
  std::string error;

  // em [nloc, nnei_i, nnei_j] fits (2,000,000 * 10 * 10 = 2e8) and SE-T
  // reduced descriptor [nloc, last_layer_size] fits (2e6 * 16 = 3.2e7),
  // while SE-T-TEBD unreduced descriptor [nloc, nnei_i, nnei_j, 16] = 3.2e9
  // overflows signed 32-bit int.
  EXPECT_TRUE(deepmd::tabulate_validate_se_t_index_ranges(
      2000000, 10, 10, 16, false, em_elements, error));
  EXPECT_EQ(em_elements, 200000000LL);

  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_t_index_ranges(
      2000000, 10, 10, 16, true, em_elements, error));
  EXPECT_NE(error.find("descriptor flattened index range"), std::string::npos);

  // SE-T-TEBD right below 2^31 passes.
  EXPECT_TRUE(deepmd::tabulate_validate_se_t_index_ranges(
      1342177, 10, 10, 16, true, em_elements, error));
  EXPECT_EQ(em_elements, 134217700LL);

  // em flattened overflow fails for both SE-T and SE-T-TEBD.
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_t_index_ranges(
      200000, 100, 108, 1, false, em_elements, error));
  EXPECT_NE(error.find("em flattened index range"), std::string::npos);

  // SE-T descriptor [nloc, last_layer_size] overflow fails even if nnei_i == 0.
  error.clear();
  EXPECT_FALSE(deepmd::tabulate_validate_se_t_index_ranges(
      2000000, 0, 1, 1100, false, em_elements, error));
  EXPECT_NE(error.find("descriptor flattened index range"), std::string::npos);

  // SE-T-TEBD with nnei_i == 0 has an empty descriptor [nloc, 0, nnei_j, lls].
  EXPECT_TRUE(deepmd::tabulate_validate_se_t_index_ranges(
      2000000, 0, 1, 1100, true, em_elements, error));
  EXPECT_EQ(em_elements, 0);
}

TEST(TestTabulateValidation, SeRFlattenedIndexRanges) {
  std::string error;

  // em [nloc, nnei] fits (1e7 * 200 = 2e9), descriptor [nloc, nnei, 2] = 4e9
  // overflows 32-bit int.
  EXPECT_TRUE(
      deepmd::tabulate_validate_se_r_index_ranges(10000000, 200, 1, error));

  error.clear();
  EXPECT_FALSE(
      deepmd::tabulate_validate_se_r_index_ranges(10000000, 200, 2, error));
  EXPECT_NE(error.find("descriptor flattened index range"), std::string::npos);

  // em [nloc, nnei] itself overflows 32-bit int.
  error.clear();
  EXPECT_FALSE(
      deepmd::tabulate_validate_se_r_index_ranges(10000000, 215, 1, error));
  EXPECT_NE(error.find("em flattened index range"), std::string::npos);

  // Empty neighbor axis has empty em and empty descriptor.
  EXPECT_TRUE(
      deepmd::tabulate_validate_se_r_index_ranges(10000000, 0, 1024, error));
}

}  // namespace
