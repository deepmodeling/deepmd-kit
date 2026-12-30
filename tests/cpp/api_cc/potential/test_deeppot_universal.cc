// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"
#include "deeppot_universal_test_common.h"

namespace {

using namespace deepmd_test::universal;

template <typename ValueType>
void check_lmp_nlist_skin_below_model_width(deepmd::DeepPot& dp,
                                            const deepmd_test::DeepPotRef& ref,
                                            const double tol,
                                            const bool set_mapping = true) {
  const int natoms = static_cast<int>(deepmd_test::deeppot_atype().size());
  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  const std::vector<int> atype = deepmd_test::deeppot_atype();
  const std::vector<ValueType> box(deepmd_test::deeppot_box().begin(),
                                   deepmd_test::deeppot_box().end());
  const float rc = static_cast<float>(dp.cutoff());
  const int nloc = natoms;
  std::vector<ValueType> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int>> nlist_wide;
  _build_nlist<ValueType>(nlist_wide, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc * 2);

  const double rc2 = static_cast<double>(rc) * static_cast<double>(rc);
  bool has_skin_neighbor = false;
  std::vector<std::vector<int>> nlist_skin(nlist_wide.size());
  for (size_t ii = 0; ii < nlist_wide.size(); ++ii) {
    bool added_skin_neighbor = false;
    for (const int jj : nlist_wide[ii]) {
      const double dx = static_cast<double>(coord_cpy[jj * 3]) -
                        static_cast<double>(coord_cpy[ii * 3]);
      const double dy = static_cast<double>(coord_cpy[jj * 3 + 1]) -
                        static_cast<double>(coord_cpy[ii * 3 + 1]);
      const double dz = static_cast<double>(coord_cpy[jj * 3 + 2]) -
                        static_cast<double>(coord_cpy[ii * 3 + 2]);
      const double rr = dx * dx + dy * dy + dz * dz;
      if (rr <= rc2) {
        nlist_skin[ii].push_back(jj);
      } else if (!added_skin_neighbor) {
        nlist_skin[ii].push_back(jj);
        added_skin_neighbor = true;
        has_skin_neighbor = true;
      }
    }
  }
  ASSERT_TRUE(has_skin_neighbor);

  const int nall = static_cast<int>(coord_cpy.size() / 3);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_skin);
  if (set_mapping) {
    inlist.mapping = mapping.data();
  }

  for (int ago = 0; ago < 2; ++ago) {
    double energy = 0.0;
    std::vector<ValueType> force_all(nall * 3, 0.0);
    std::vector<ValueType> virial(9, 0.0);
    dp.compute(energy, force_all, virial, coord_cpy, atype_cpy, box,
               nall - nloc, inlist, ago);

    std::vector<ValueType> force;
    _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3);
    expect_reference(energy, force, virial, ref, tol);
  }
}

TEST(UniversalDeepPotTest, Inference) {
  deepmd::DeepPot dp(DP_TEST_MODELS "/deeppot_sea.pt2");
  const auto& ref = deepmd_test::sea_deeppot_ref();
  std::string type_map;

  EXPECT_DOUBLE_EQ(dp.cutoff(), ref.cutoff);
  EXPECT_EQ(dp.numb_types(), ref.numb_types);
  EXPECT_EQ(dp.numb_types_spin(), ref.numb_types_spin);
  EXPECT_EQ(dp.dim_fparam(), ref.dim_fparam);
  EXPECT_EQ(dp.dim_aparam(), ref.dim_aparam);
  EXPECT_EQ(dp.is_aparam_nall(), ref.aparam_nall);
  EXPECT_EQ(dp.has_default_fparam(), ref.has_default_fparam);
  dp.get_type_map(type_map);
  EXPECT_EQ(type_map, ref.type_map);
  EXPECT_FALSE(dp.supports_device_edge_inference());
  EXPECT_FALSE(dp.uses_canonical_graph_inference());
  check_sea<double, deepmd::InputNlist>(dp, 1e-10);
  check_sea<float, deepmd::InputNlist>(dp, 1e-4);
  for (bool mapping : {false, true}) {
    check_lmp_nlist_skin_below_model_width<double>(dp, ref, 1e-10, mapping);
    check_lmp_nlist_skin_below_model_width<float>(dp, ref, 1e-4, mapping);
  }
  deepmd_test::multiframe::check_frames<double>(dp);
  deepmd_test::multiframe::check_frames<float>(dp);
}

struct VariantDeepPotCase {
  std::string name;
  bool incompatible_with_lsan = false;
  double float_finite_difference_tol = -1.0;
};

class VariantDeepPotTest : public ::testing::TestWithParam<VariantDeepPotCase> {
};

template <typename T>
void check_variant(deepmd::DeepPot& dp,
                   const VariantDeepPotCase& param,
                   const deepmd_test::DeepPotRef& ref,
                   const deepmd_test::DeepPotRef& no_pbc_ref,
                   double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  Frame<T> frame;
  check_finite_difference<T>(dp, std::is_same<T, float>::value
                                     ? param.float_finite_difference_tol
                                     : -1.0);
  check_periodic<deepmd::InputNlist>(dp, frame, ref, tol, true);
  SCOPED_TRACE("nonperiodic");
  frame.box.clear();
  for (bool atomic : {false, true}) {
    frame.check(dp, no_pbc_ref, tol, atomic);
    frame.template check_external<deepmd::InputNlist>(
        dp, no_pbc_ref, tol, dp.cutoff(), false, atomic);
  }
}

TEST_P(VariantDeepPotTest, Inference) {
  const auto& param = GetParam();
  const auto path = DP_TEST_MODELS "/deeppot_" + param.name;
#ifdef DP_TEST_LSAN
  if (param.incompatible_with_lsan) {
    GTEST_SKIP() << "AOTInductor backward is incompatible with LeakSanitizer";
  }
#endif
  deepmd::DeepPot dp(path + ".pt2");
  deepmd_test::ExpectedRef file;
  file.load(path + ".expected");
  const auto periodic = read_reference(file, "pbc");
  const auto nonperiodic = read_reference(file, "nopbc");
  check_variant<double>(dp, param, periodic, nonperiodic, 1e-10);
  check_variant<float>(dp, param, periodic, nonperiodic, 1e-4);
}

INSTANTIATE_TEST_SUITE_P(
    ModelVariants,
    VariantDeepPotTest,
    ::testing::Values(VariantDeepPotCase{"dpa1"},
                      VariantDeepPotCase{"dpa1_graph"},
                      VariantDeepPotCase{"dpa2_graph", true},
                      VariantDeepPotCase{"dpa2"},
                      VariantDeepPotCase{"dpa3"},
                      VariantDeepPotCase{"dpa4_graph", true, 3e-2}),
    [](const ::testing::TestParamInfo<VariantDeepPotCase>& info) {
      return info.param.name;
    });

void check_zeroed_outputs(deepmd::DeepPot& dp) {
  const std::vector<double>& coord = deepmd_test::deeppot_coord();
  const std::vector<double>& box = deepmd_test::deeppot_box();
  // Every atom is virtual, so there are no real atoms to evaluate.
  const std::vector<int> atype(deepmd_test::fparam_aparam_atype().size(), -1);
  const int natoms = static_cast<int>(atype.size());

  // Output vectors reused from a previous step must be overwritten.
  std::vector<double> energy(1, 42.0);
  std::vector<double> force(natoms * 3, 42.0);
  std::vector<double> virial(9, 42.0);
  std::vector<double> atomic_energy(natoms, 42.0);
  std::vector<double> atomic_virial(natoms * 9, 42.0);
  dp.compute(energy, force, virial, atomic_energy, atomic_virial, coord, atype,
             box, deepmd_test::fparam_value(), deepmd_test::aparam_value());

  // Check the sizes first so the loop below cannot pass on cleared buffers.
  ASSERT_EQ(energy.size(), 1u);
  ASSERT_EQ(force.size(), static_cast<std::size_t>(natoms * 3));
  ASSERT_EQ(virial.size(), 9u);
  ASSERT_EQ(atomic_energy.size(), static_cast<std::size_t>(natoms));
  ASSERT_EQ(atomic_virial.size(), static_cast<std::size_t>(natoms * 9));
  for (const auto* values :
       {&energy, &force, &virial, &atomic_energy, &atomic_virial}) {
    for (const double value : *values) {
      EXPECT_EQ(value, 0.0);
    }
  }
}

TEST(FParamAParamDeepPotTest, Inference) {
  deepmd::DeepPot dp(DP_TEST_MODELS "/fparam_aparam.pt2");
  EXPECT_EQ(dp.dim_fparam(), 1);
  EXPECT_EQ(dp.dim_aparam(), 1);
  EXPECT_FALSE(dp.has_default_fparam());
  std::string type_map;
  dp.get_type_map(type_map);
  EXPECT_EQ(type_map, "O");
  EXPECT_DOUBLE_EQ(dp.cutoff(), 6.0);
  check_zeroed_outputs(dp);
  check_fparam<double, deepmd::InputNlist>(dp, 1e-7);
  check_fparam<float, deepmd::InputNlist>(dp, 1e-4);
  deepmd_test::multiframe::check_parameters<double, deepmd::deepmd_exception>(
      dp);
  deepmd_test::multiframe::check_parameters<float, deepmd::deepmd_exception>(
      dp);
  Frame<double> frame;
  double energy;
  std::vector<double> force, virial;
  EXPECT_THROW(dp.compute(energy, force, virial, frame.coord,
                          deepmd_test::fparam_aparam_atype(), frame.box, {},
                          deepmd_test::aparam_value()),
               deepmd::deepmd_exception);
}

template <typename T>
void check_default_fparam(deepmd::DeepPot& dp,
                          const deepmd_test::DeepPotRef& ref,
                          const std::vector<T>& fparam,
                          double tol) {
  Frame<T> frame;
  frame.types = deepmd_test::fparam_aparam_atype();
  frame.fparam = fparam;
  frame.aparam = cast_values<T>(deepmd_test::aparam_value());
  frame.check(dp, ref, tol, false);
  frame.template check_external<deepmd::InputNlist>(dp, ref, tol, dp.cutoff(),
                                                    true, false);
  using deepmd_test::multiframe::join;
  deepmd_test::multiframe::Results<T> out;
  dp.compute(out.energy, out.force, out.virial, join(frame.coord, frame.coord),
             frame.types, join(frame.box, frame.box), frame.fparam,
             join(frame.aparam, frame.aparam));
  out.check(ref, ref, false);
}

TEST(DefaultFParamDeepPotTest, Inference) {
  deepmd::DeepPot dp(DP_TEST_MODELS "/fparam_aparam_default.pt2");
  EXPECT_EQ(dp.dim_fparam(), 1);
  EXPECT_EQ(dp.dim_aparam(), 1);
  EXPECT_TRUE(dp.has_default_fparam());
  deepmd_test::ExpectedRef file;
  file.load(DP_TEST_MODELS "/fparam_aparam_default.expected");
  for (const bool use_default : {true, false}) {
    SCOPED_TRACE(use_default ? "stored default" : "explicit override");
    const auto ref = read_reference(file, use_default ? "default" : "override");
    std::vector<double> fparam;
    if (!use_default) {
      fparam = {0.5};
    }
    check_default_fparam<double>(dp, ref, fparam, 1e-7);
    check_default_fparam<float>(dp, ref, cast_values<float>(fparam), 1e-4);
  }
  const std::vector<double> coord = deepmd_test::deeppot_coord();
  const std::vector<int> atype = deepmd_test::fparam_aparam_atype();
  const std::vector<double> box = deepmd_test::deeppot_box();
  const std::vector<double> aparam = deepmd_test::aparam_value();
  const std::vector<double> invalid_fparam = {0.1, 0.2};
  double energy = 0.0;
  std::vector<double> force, virial;

  EXPECT_THROW(dp.compute(energy, force, virial, coord, atype, box,
                          invalid_fparam, aparam),
               deepmd::deepmd_exception);
}

}  // namespace
