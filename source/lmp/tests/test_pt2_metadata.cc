// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "../../tests/infer/pt2_metadata.h"
#include "../pt2_metadata.h"

TEST(TestLammpsMetadata, reads_compressed_canonical_slab) {
  const auto archive = deepmd_test::canonical_metadata_archive();
  const auto slab = LAMMPS_NS::detect_canonical_slab(archive.name);
  EXPECT_EQ(slab.hops, 3);
  EXPECT_EQ(slab.node_bytes, 14400);
  EXPECT_EQ(slab.fixed_bytes, 1179648);
}
