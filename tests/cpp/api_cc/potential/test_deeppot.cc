// SPDX-License-Identifier: LGPL-3.0-or-later
// External neighbor lists and batched calls to the SE-A potential.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"
#include "deeppot_universal_test_common.h"
#include "model_test_utils.h"
#include "neighbor_list.h"

template <class VALUETYPE>
class TestInferDeepPotA : public ::testing::Test {
 protected:
  const deepmd_test::DeepPotRef& ref = deepmd_test::sea_deeppot_ref();
  std::vector<VALUETYPE> coord = deepmd_test::universal::cast_values<VALUETYPE>(
      deepmd_test::deeppot_coord());
  std::vector<int> atype = deepmd_test::deeppot_atype();
  std::vector<VALUETYPE> box = deepmd_test::universal::cast_values<VALUETYPE>(
      deepmd_test::deeppot_box());
  int natoms = static_cast<int>(atype.size());

  static deepmd::DeepPot dp;

  static void SetUpTestSuite() { dp.init(DP_TEST_MODELS "/deeppot_sea.pt2"); }

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDeepPotA<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestInferDeepPotA, ValueTypes);

TYPED_TEST(TestInferDeepPotA, cpu_lmp_nlist_atomic) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  deepmd::DeepPot& dp = this->dp;
  float rc = dp.cutoff();
  int nloc = coord.size() / 3;
  std::vector<VALUETYPE> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int> > nlist_data;
  _build_nlist<VALUETYPE>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_data);
  double ener;
  std::vector<VALUETYPE> force_, atom_ener_, atom_vir_, virial;
  std::vector<VALUETYPE> force, atom_ener, atom_vir;
  ASSERT_GT(nall, nloc);
  atom_ener_.assign(nall, 1);
  dp.compute(ener, force_, virial, atom_ener_, atom_vir_, coord_cpy, atype_cpy,
             box, nall - nloc, inlist, 0);
  ASSERT_EQ(atom_ener_.size(), nall);
  for (int i = nloc; i < nall; ++i) {
    EXPECT_EQ(atom_ener_[i], 0);
  }
  ASSERT_EQ(force_.size(), nall * 3);
  ASSERT_EQ(atom_vir_.size(), nall * 9);
  // The caller reduces periodic-image derivatives to their owners.
  const auto nonzero = [](VALUETYPE v) { return std::abs(v) > EPSILON; };
  EXPECT_TRUE(std::any_of(force_.begin() + nloc * 3, force_.end(), nonzero));
  EXPECT_TRUE(
      std::any_of(atom_vir_.begin() + nloc * 9, atom_vir_.end(), nonzero));
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);
  _fold_back<VALUETYPE>(atom_ener, atom_ener_, mapping, nloc, nall, 1);
  _fold_back<VALUETYPE>(atom_vir, atom_vir_, mapping, nloc, nall, 9);

  deepmd_test::universal::expect_atomic_reference(
      ener, force, virial, atom_ener, atom_vir, this->ref, EPSILON);

  // Remove one owner and its images without changing the external list size.
  for (int i = 0; i < nall; ++i) {
    if (mapping[i] == 0) {
      atype_cpy[i] = -1;
    }
  }
  dp.compute(ener, force_, virial, atom_ener_, atom_vir_, coord_cpy, atype_cpy,
             box, nall - nloc, inlist, 0);
  ASSERT_EQ(force_.size(), nall * 3);
  ASSERT_EQ(atom_ener_.size(), nall);
  ASSERT_EQ(atom_vir_.size(), nall * 9);
  _fold_back(force, force_, mapping, nloc, nall, 3);
  _fold_back(atom_ener, atom_ener_, mapping, nloc, nall, 1);
  _fold_back(atom_vir, atom_vir_, mapping, nloc, nall, 9);
  double live_energy;
  std::vector<VALUETYPE> live_virial;
  dp.compute(live_energy, force_, live_virial, atom_ener_, atom_vir_,
             std::vector<VALUETYPE>(coord.begin() + 3, coord.end()),
             std::vector<int>(atype.begin() + 1, atype.end()), box);
  check_filtered_totals(ener, virial, live_energy, live_virial);
  check_removed_atom(force, force_, 3);
  check_removed_atom(atom_ener, atom_ener_, 1);
  check_removed_atom(atom_vir, atom_vir_, 9);
}

TYPED_TEST(TestInferDeepPotA, cpu_lmp_nlist_oversized) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  deepmd::DeepPot& dp = this->dp;
  float rc = dp.cutoff();
  int nloc = coord.size() / 3;
  std::vector<VALUETYPE> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int> > nlist_data;
  _build_nlist<VALUETYPE>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  // Pad with extra -1 entries and shuffle to create oversized nlist
  std::vector<std::vector<int> > nlist_oversized;
  _pad_shuffle_nlist(nlist_oversized, nlist_data, 200);
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_oversized);

  double ener;
  std::vector<VALUETYPE> force_(nall * 3, 0.0), virial(9, 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  deepmd_test::universal::expect_reference(ener, force, virial, this->ref,
                                           EPSILON);

  // The shuffled rows must actually move interactions beyond the first slot.
  for (auto& row : nlist_oversized) {
    row.resize(1);
  }
  convert_nlist(inlist, nlist_oversized);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  _fold_back(force, force_, mapping, nloc, nall, 3);
  const auto total_v = deepmd_test::total_virial(this->ref);
  bool differs = fabs(ener - deepmd_test::total_energy(this->ref)) > 1e-3;
  for (std::size_t i = 0; i < this->ref.force.size(); ++i) {
    differs |= fabs(force.at(i) - this->ref.force[i]) > 1e-3;
  }
  for (std::size_t i = 0; i < total_v.size(); ++i) {
    differs |= fabs(virial.at(i) - total_v[i]) > 1e-3;
  }
  EXPECT_TRUE(differs);
}

TYPED_TEST(TestInferDeepPotA, cpu_lmp_nlist_empty_subdomain) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  int& natoms = this->natoms;
  deepmd::DeepPot& dp = this->dp;

  // Pass coord/atype as-is; the model sees them, but `dp.compute` only
  // uses the provided InputNlist for neighbor information.
  int nall = natoms;
  std::vector<std::vector<int> > nlist_data(natoms);  // every row empty
  std::vector<int> ilist(natoms), numneigh(natoms);
  std::vector<int*> firstneigh(natoms);
  deepmd::InputNlist inlist(natoms, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_data);

  double ener;
  std::vector<VALUETYPE> force(nall * 3, 0.0), virial(9, 0.0);
  // Must not throw: zero-neighbor input is legal and expected under some
  // spatial-partitioning configurations.
  ASSERT_NO_THROW(
      dp.compute(ener, force, virial, coord, atype, box, 0, inlist, 0));
  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);
  EXPECT_TRUE(std::isfinite(ener));
  // Isolated atoms have no interaction forces or virial.
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_TRUE(std::isfinite(force[ii]));
    EXPECT_LT(fabs(force[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_TRUE(std::isfinite(virial[ii]));
    EXPECT_LT(fabs(virial[ii]), EPSILON);
  }

  // Omitting every center has the same meaning as explicit empty rows.
  double isolated;
  std::vector<VALUETYPE> isolated_force, isolated_virial;
  dp.compute(isolated, isolated_force, isolated_virial, coord, atype, box, 0,
             deepmd::InputNlist{}, 0);
  EXPECT_NEAR(ener, isolated, EPSILON);
  EXPECT_EQ(force, isolated_force);
  EXPECT_EQ(virial, isolated_virial);

  // A partition containing only images contributes no isolated-atom bias.
  std::vector<VALUETYPE> atom_energy, atom_virial;
  for (int ago : {0, 1}) {
    dp.compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
               nall, deepmd::InputNlist{}, ago);
    EXPECT_EQ(ener, 0);
    EXPECT_EQ(force, std::vector<VALUETYPE>(3 * nall, 0));
    EXPECT_EQ(virial, std::vector<VALUETYPE>(9, 0));
    EXPECT_EQ(atom_energy, std::vector<VALUETYPE>(nall, 0));
    EXPECT_EQ(atom_virial, std::vector<VALUETYPE>(9 * nall, 0));
  }
}

TYPED_TEST(TestInferDeepPotA, cpu_optional_atomic_virial) {
  using VALUETYPE = TypeParam;
  deepmd::DeepPot dp_no_av;
  ASSERT_NO_THROW(
      dp_no_av.init(DP_TEST_MODELS "/deeppot_sea_no_atomic_virial.pt2"));

  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;

  float rc = dp_no_av.cutoff();
  int nloc = coord.size() / 3;
  std::vector<VALUETYPE> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int> > nlist_data;
  _build_nlist<VALUETYPE>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_data);

  double ener;
  std::vector<VALUETYPE> force(nall * 3, 0.0), virial(9, 0.0), atom_ener,
      atom_vir;
  EXPECT_THROW(
      dp_no_av.compute(ener, force, virial, atom_ener, atom_vir, coord_cpy,
                       atype_cpy, box, nall - nloc, inlist, 0),
      deepmd::deepmd_exception);
  EXPECT_NO_THROW(dp_no_av.compute(ener, force, virial, coord_cpy, atype_cpy,
                                   box, nall - nloc, inlist, 0));
  dp_no_av.compute(ener, force, virial, {&atom_ener, nullptr}, coord_cpy,
                   atype_cpy, box, nall - nloc, inlist, 1);
  ASSERT_EQ(atom_ener.size(), static_cast<size_t>(nall));
  for (int i = 0; i < nall; ++i) {
    EXPECT_NEAR(atom_ener[i], i < nloc ? this->ref.atomic_energy[i] : 0,
                EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotA, cpu_build_nlist_nframes) {
  using namespace deepmd_test::multiframe;
  const std::vector<double> second = {10.06, 5.71,  11.16, 9.07, 1.22, 12.68,
                                      9.89,  10.22, 1.67,  5.86, 4.82, 12.05,
                                      8.37,  10.70, 5.76,  2.95, 7.21, 0.83};
  auto other_types = this->atype;
  other_types.back() = 0;
  const auto coord =
      join(this->coord, deepmd_test::universal::cast_values<TypeParam>(second));
  const auto types = join(this->atype, other_types);
  auto cell = deepmd_test::deeppot_box();
  for (const auto* ref : {&this->ref, &deepmd_test::sea_deeppot_no_pbc_ref()}) {
    SCOPED_TRACE(cell.empty() ? "nonperiodic" : "periodic");
    deepmd_test::DeepPotRef other;
    double energy;
    std::vector<double> virial;
    this->dp.compute(energy, other.force, virial, other.atomic_energy,
                     other.atomic_virial, second, other_types, cell);
    EXPECT_GT(std::abs(energy - deepmd_test::total_energy(*ref)), 1e-10);

    const auto box = deepmd_test::universal::cast_values<TypeParam>(cell);
    Results<TypeParam> out;
    this->dp.compute_mixed_type(out.energy, out.force, out.virial, 2, coord,
                                types, join(box, box));
    out.check(*ref, other, false);
    cell.clear();
  }
}
