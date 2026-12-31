// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "SimulationRegion.h"
#include "components.h"
#include "coord.h"
#include "device_box.h"
#include "device_buffer.h"
#include "region.h"

class TestRegion : public ::testing::TestWithParam<bool> {
 protected:
  std::vector<double> ref_boxt = {3.27785716,  0.09190842,  0.14751448,
                                  0.02331264,  4.36482777,  -0.2999871,
                                  -0.47510999, -0.38123489, 5.33561809};
  double expected_vol = 76.26958621360133;
  // rec_boxt = boxt^{-T}
  std::vector<double> ref_rec_boxt = {
      3.0385229041853185e-01,  2.3783430948044884e-04, 2.7073513689027690e-02,
      -7.1670232142159460e-03, 2.3022911797728179e-01, 1.5811897837543720e-02,
      -8.8035961973365381e-03, 1.2937710358702505e-02, 1.8756020637229892e-01};
  std::vector<double> ref_rp = {1.5, 2.5, 3.5};
  std::vector<double> ref_ri = {
      0.5511303193130958,
      0.6201639025532836,
      0.6755996039037975,
  };

  void SetUp() override {
    // Exchanging two lattice vectors reverses handedness. The reciprocal
    // vectors and fractional components follow the same permutation.
    if (GetParam()) {
      std::swap_ranges(ref_boxt.begin(), ref_boxt.begin() + 3,
                       ref_boxt.begin() + 3);
      std::swap_ranges(ref_rec_boxt.begin(), ref_rec_boxt.begin() + 3,
                       ref_rec_boxt.begin() + 3);
      std::swap(ref_ri[0], ref_ri[1]);
    }
  }
};

INSTANTIATE_TEST_SUITE_P(Handedness, TestRegion, ::testing::Bool());

TEST(RegionStorage, copies_preserve_ownership) {
  deepmd::Region<double> cell;
  const double box[] = {2., 0., 0., 0., 3., 0., 0., 0., 4.};
  deepmd::init_region_cpu(cell, box);
  auto copy = cell;
  cell.boxt[0] = cell.rec_boxt[0] = 0.;
  EXPECT_EQ(copy.boxt[0], 2.);
  EXPECT_EQ(copy.rec_boxt[0], 0.5);
  deepmd::Region<double> view(cell.boxt, cell.rec_boxt);
  copy = view;
  cell.boxt[0] = 3.;
  EXPECT_EQ(copy.boxt[0], 3.);
  view = cell;
  cell.boxt[0] = 4.;
  EXPECT_EQ(view.boxt[0], 3.);
}

TEST_P(TestRegion, simulation_region) {
  SimulationRegion<double> region;
  region.reinitBox(&ref_boxt[0]);
  EXPECT_NEAR(region.getVolume(), expected_vol, 1e-10);
  const double* rec_boxt = region.getRecBoxTensor();
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(rec_boxt[ii] - ref_rec_boxt[ii]), 1e-10);
  }
  double ri[3];
  region.phys2Inter(ri, &ref_rp[0]);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_LT(fabs(ri[ii] - ref_ri[ii]), 1e-10);
  }

  // Reflecting both the cell and the point preserves fractional coordinates.
  const double swap_xy[] = {0, 1, 0, 1, 0, 0, 0, 0, 1};
  const double reflected[] = {ref_rp[1], ref_rp[0], ref_rp[2]};
  region.affineTransform(swap_xy);
  EXPECT_NEAR(region.getVolume(), expected_vol, 1e-10);
  region.phys2Inter(ri, reflected);
  for (int d = 0; d < 3; ++d) {
    EXPECT_NEAR(ri[d], ref_ri[d], 1e-10);
  }
}

TEST_P(TestRegion, cpu) {
  deepmd::Region<double> region;
  init_region_cpu(region, &ref_boxt[0]);
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(region.rec_boxt[ii] - ref_rec_boxt[ii]), 1e-10);
  }
  double vol = volume_cpu(region);
  EXPECT_LT(fabs(vol - expected_vol), 1e-10);
  double ri[3];
  convert_to_inter_cpu(ri, region, &ref_rp[0]);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_LT(fabs(ri[ii] - ref_ri[ii]), 1e-10);
  }
  double rp2[3];
  convert_to_phys_cpu(rp2, region, ri);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_LT(fabs(rp2[ii] - ref_rp[ii]), 1e-10);
  }
  double rp[3];
  convert_to_phys_cpu(rp, region, &ref_ri[0]);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_LT(fabs(rp[ii] - ref_rp[ii]), 1e-10);
  }
  double ri2[3];
  convert_to_inter_cpu(ri2, region, rp);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_LT(fabs(ri2[ii] - ref_ri[ii]), 1e-10);
  }
  convert_to_phys_cpu(ri, region, ri);
  convert_to_inter_cpu(rp, region, rp);
  for (int d = 0; d < 3; ++d) {
    EXPECT_DOUBLE_EQ(ri[d], rp2[d]);
    EXPECT_DOUBLE_EQ(rp[d], ri2[d]);
  }
  // A whole lattice translation must wrap back to the same point.
  for (int d = 0; d < 3; ++d) {
    rp[d] = ref_rp[d] - ref_boxt[d];
  }
  normalize_coord_cpu(rp, 1, region);
  for (int d = 0; d < 3; ++d) {
    EXPECT_NEAR(rp[d], ref_rp[d], 1e-10);
  }
}
#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST_P(TestRegion, gpu) {
  using deepmd_test::DeviceBuffer;
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, ref_boxt.data());
  DeviceBuffer<double> box(deepmd_test::box_data(region));
  deepmd::Region<double> device_region(box.data(), box.data() + 9);
  DeviceBuffer<double> volume(1);
  deepmd::volume_gpu(volume.data(), device_region);
  double actual_volume;
  deepmd::memcpy_device_to_host(volume.data(), &actual_volume, 1);
  EXPECT_LT(std::abs(actual_volume - expected_vol), 1e-10);

  DeviceBuffer<double> physical(ref_rp), fractional(ref_ri);
  DeviceBuffer<double> ri(3), rp(3);
  std::vector<double> result(3);
  deepmd::convert_to_inter_gpu(ri.data(), device_region, physical.data());
  deepmd::memcpy_device_to_host(ri.data(), result);
  deepmd_test::expect_components(result, ref_ri, 1e-10, 3);
  deepmd::convert_to_phys_gpu(rp.data(), device_region, ri.data());
  deepmd::memcpy_device_to_host(rp.data(), result);
  deepmd_test::expect_components(result, ref_rp, 1e-10, 3);

  deepmd::convert_to_phys_gpu(rp.data(), device_region, fractional.data());
  deepmd::memcpy_device_to_host(rp.data(), result);
  deepmd_test::expect_components(result, ref_rp, 1e-10, 3);
  deepmd::convert_to_phys_gpu(fractional.data(), device_region,
                              fractional.data());
  deepmd::memcpy_device_to_host(fractional.data(), result);
  deepmd_test::expect_components(result, ref_rp, 1e-10, 3);
  deepmd::convert_to_inter_gpu(physical.data(), device_region, physical.data());
  deepmd::memcpy_device_to_host(physical.data(), result);
  deepmd_test::expect_components(result, ref_ri, 1e-10, 3);
  deepmd::convert_to_inter_gpu(ri.data(), device_region, rp.data());
  deepmd::memcpy_device_to_host(ri.data(), result);
  deepmd_test::expect_components(result, ref_ri, 1e-10, 3);
}
#endif
