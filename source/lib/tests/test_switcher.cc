// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "env_mat.h"
#include "prod_env_mat.h"
#include "soft_min_switch.h"
#include "switcher.h"

namespace {

void reference_spline5_double(double& vv,
                              double& dd,
                              const double xx,
                              const double rmin,
                              const double rmax) {
  if (xx < rmin) {
    vv = 1.0;
    dd = 0.0;
  } else if (xx < rmax) {
    const double uu = (xx - rmin) / (rmax - rmin);
    const double du = 1.0 / (rmax - rmin);
    vv = uu * uu * uu * (-6.0 * uu * uu + 15.0 * uu - 10.0) + 1.0;
    dd = (3.0 * uu * uu * (-6.0 * uu * uu + 15.0 * uu - 10.0) +
          uu * uu * uu * (-12.0 * uu + 15.0)) *
         du;
  } else {
    vv = 0.0;
    dd = 0.0;
  }
}

}  // namespace

TEST(TestSpline5Switch, DoublePreservesNonDyadicCutoffPrecision) {
  // Non-dyadic cutoffs (3.9 and 4.8) round upward by ~9.5e-8 and ~1.9e-7 when
  // narrowed through float32. Verify FPTYPE=double retains full binary64
  // bounds.
  const double rmin = 3.9;
  const double rmax = 4.8;

  double vv = 0.0;
  double dd = -1.0;
  deepmd::spline5_switch(vv, dd, 3.85, rmin, rmax);
  EXPECT_DOUBLE_EQ(vv, 1.0);
  EXPECT_DOUBLE_EQ(dd, 0.0);

  deepmd::spline5_switch(vv, dd, rmin, rmin, rmax);
  EXPECT_DOUBLE_EQ(vv, 1.0);
  EXPECT_DOUBLE_EQ(dd, 0.0);

  // Point strictly inside (rmin, static_cast<double>(3.9f)): float-narrowed
  // rmin previously misclassified this interior point into the xx < rmin
  // branch.
  const double xx_just_above_rmin = 3.90000005;
  ASSERT_GT(xx_just_above_rmin, rmin);
  ASSERT_LT(xx_just_above_rmin, static_cast<double>(static_cast<float>(rmin)));
  double vv_ref = 0.0;
  double dd_ref = 0.0;
  reference_spline5_double(vv_ref, dd_ref, xx_just_above_rmin, rmin, rmax);
  deepmd::spline5_switch(vv, dd, xx_just_above_rmin, rmin, rmax);
  EXPECT_NEAR(vv, vv_ref, 1e-15);
  EXPECT_NEAR(dd, dd_ref, 1e-15);
  EXPECT_LT(dd, 0.0);

  for (int i = 1; i < 64; ++i) {
    const double xx = rmin + (rmax - rmin) * (static_cast<double>(i) / 64.0);
    reference_spline5_double(vv_ref, dd_ref, xx, rmin, rmax);
    deepmd::spline5_switch(vv, dd, xx, rmin, rmax);
    EXPECT_NEAR(vv, vv_ref, 1e-15);
    EXPECT_NEAR(dd, dd_ref, 1e-15);
  }

  deepmd::spline5_switch(vv, dd, rmax, rmin, rmax);
  EXPECT_DOUBLE_EQ(vv, 0.0);
  EXPECT_DOUBLE_EQ(dd, 0.0);

  deepmd::spline5_switch(vv, dd, 4.95, rmin, rmax);
  EXPECT_DOUBLE_EQ(vv, 0.0);
  EXPECT_DOUBLE_EQ(dd, 0.0);
}

TEST(TestSpline5Switch, MixedFloatBoundsDeduceFromFptypeArguments) {
  // Callers such as env_mat_a_cpu<double> pass double (vv, dd, xx) alongside
  // float (rmin, rmax); non-deduced bound parameters must keep deduction clean.
  const float rmin_f = 3.9f;
  const float rmax_f = 4.8f;

  double vv_d = 0.0;
  double dd_d = 0.0;
  const double xx_d = 4.25;
  deepmd::spline5_switch(vv_d, dd_d, xx_d, rmin_f, rmax_f);
  double vv_ref = 0.0;
  double dd_ref = 0.0;
  reference_spline5_double(vv_ref, dd_ref, xx_d, static_cast<double>(rmin_f),
                           static_cast<double>(rmax_f));
  EXPECT_NEAR(vv_d, vv_ref, 1e-15);
  EXPECT_NEAR(dd_d, dd_ref, 1e-15);

  float vv_f = 0.0f;
  float dd_f = 0.0f;
  const float xx_f = 4.25f;
  deepmd::spline5_switch(vv_f, dd_f, xx_f, rmin_f, rmax_f);
  EXPECT_NEAR(static_cast<double>(vv_f), vv_ref, 1e-6);
  EXPECT_NEAR(static_cast<double>(dd_f), dd_ref, 1e-6);
}

TEST(TestSpline5Switch, SoftMinSwitchCpuDoublePreservesCutoffBounds) {
  const double rmin = 3.9;
  const double rmax = 4.8;
  const double dist = 4.25;
  const double alpha = 0.5;
  const std::vector<double> rij = {dist, 0.0, 0.0};
  const std::vector<int> nlist = {0};
  double sw_value = 0.0;
  std::vector<double> sw_deriv(3, 0.0);

  deepmd::soft_min_switch_cpu(&sw_value, sw_deriv.data(), rij.data(),
                              nlist.data(), 1, 1, alpha, rmin, rmax);

  double vv_ref = 0.0;
  double dd_ref = 0.0;
  reference_spline5_double(vv_ref, dd_ref, dist, rmin, rmax);
  EXPECT_NEAR(sw_value, vv_ref, 1e-15);
  // For a single neighbor along +x, smin == r and dsmin/dx == 1, so
  // soft_min_switch_cpu produces d(sw)/dr along rij / r.
  EXPECT_NEAR(sw_deriv[0], dd_ref, 1e-15);
  EXPECT_DOUBLE_EQ(sw_deriv[1], 0.0);
  EXPECT_DOUBLE_EQ(sw_deriv[2], 0.0);
}

TEST(TestSpline5Switch, EnvMatAndProdEnvMatDoublePreserveNonDyadicCutoffs) {
  const double rmin = 3.9;
  const double rmax = 4.8;
  const double dist = 4.25;
  const std::vector<double> posi = {0.0, 0.0, 0.0, dist, 0.0, 0.0};
  const std::vector<int> type = {0, 0};
  const std::vector<int> fmt_nlist = {1, -1};
  const std::vector<int> sec = {0, 2};

  SimulationRegion<double> region;
  std::vector<double> em_legacy, em_deriv_legacy, rij_legacy;
  env_mat_a(em_legacy, em_deriv_legacy, rij_legacy, posi, 1, type, region,
            false, 0, fmt_nlist, sec, rmin, rmax);

  std::vector<double> em_cpu, em_deriv_cpu, rij_cpu;
  deepmd::env_mat_a_cpu<double>(em_cpu, em_deriv_cpu, rij_cpu, posi, type, 0,
                                fmt_nlist, sec, rmin, rmax);
  ASSERT_EQ(em_cpu.size(), em_legacy.size());
  ASSERT_EQ(em_deriv_cpu.size(), em_deriv_legacy.size());
  for (size_t i = 0; i < em_cpu.size(); ++i) {
    EXPECT_NEAR(em_cpu[i], em_legacy[i], 1e-15);
  }
  for (size_t i = 0; i < em_deriv_cpu.size(); ++i) {
    EXPECT_NEAR(em_deriv_cpu[i], em_deriv_legacy[i], 1e-15);
  }

  int ilist_arr[2] = {0, 1};
  int numneigh_arr[2] = {1, 0};
  int neigh0[1] = {1};
  int* firstneigh_arr[2] = {neigh0, nullptr};
  deepmd::InputNlist inlist(2, ilist_arr, numneigh_arr, firstneigh_arr);
  const std::vector<double> avg(8, 0.0);
  const std::vector<double> std_ones(8, 1.0);
  std::vector<double> prod_em(16, 0.0);
  std::vector<double> prod_deriv(48, 0.0);
  std::vector<double> prod_rij(12, 0.0);
  std::vector<int> prod_nlist(4, -1);
  deepmd::prod_env_mat_a_cpu(prod_em.data(), prod_deriv.data(), prod_rij.data(),
                             prod_nlist.data(), posi.data(), type.data(),
                             inlist, 2, avg.data(), std_ones.data(), 2, 2, rmax,
                             rmin, sec);
  for (size_t i = 0; i < em_legacy.size(); ++i) {
    EXPECT_NEAR(prod_em[i], em_legacy[i], 1e-15);
  }
  for (size_t i = 0; i < em_deriv_legacy.size(); ++i) {
    EXPECT_NEAR(prod_deriv[i], em_deriv_legacy[i], 1e-15);
  }
}
