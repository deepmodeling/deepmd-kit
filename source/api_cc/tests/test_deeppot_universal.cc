// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

#include "DeepPot.h"
#include "DeepPotPTExpt.h"
#include "deeppot_universal_test_common.h"
#include "expected_ref.h"
#include "test_utils.h"

namespace {

using namespace deepmd_test::universal;

struct VariantDeepPotCase {
  std::string name;
  Backend backend;
  std::string model_path;
  std::string ref_path;
  bool no_pbc_atomic;
  bool skip_if_artifact_missing;
  double float_finite_difference_tol;
};

std::vector<VariantDeepPotCase> variant_deeppot_cases() {
  // TensorFlow and JAX references are built into the test binary.
  return {{"tensorflow_r", Backend::TensorFlow,
           "../../tests/infer/deeppot-r.pbtxt", "", false, false, -1.0},
          {"dpa_jax_savedmodel", Backend::JAX,
           "../../tests/infer/deeppot_dpa.savedmodel", "", true, false, -1.0},
          {"dpa_tf2_savedmodeltf", Backend::JAX,
           "../../tests/infer/deeppot_dpa.savedmodeltf", "", true, false, -1.0},
          {"dpa1_pytorch_pth", Backend::PyTorch,
           "../../tests/infer/deeppot_dpa1.pth",
           "../../tests/infer/deeppot_dpa1.expected", false, false, -1.0},
          {"dpa1_pytorch_pt2", Backend::PTExpt,
           "../../tests/infer/deeppot_dpa1.pt2",
           "../../tests/infer/deeppot_dpa1.expected", false, false, -1.0},
          {"dpa1_graph_ptexpt", Backend::PTExpt,
           "../../tests/infer/deeppot_dpa1_graph.pt2",
           "../../tests/infer/deeppot_dpa1_graph.expected", false, false, -1.0},
          {"dpa2_graph_ptexpt", Backend::PTExpt,
           "../../tests/infer/deeppot_dpa2_graph.pt2",
           "../../tests/infer/deeppot_dpa2_graph.expected", false, true, -1.0},
          {"dpa2_pytorch_pth", Backend::PyTorch,
           "../../tests/infer/deeppot_dpa2.pth",
           "../../tests/infer/deeppot_dpa2.expected", true, false, -1.0},
          {"dpa2_pytorch_pt2", Backend::PTExpt,
           "../../tests/infer/deeppot_dpa2.pt2",
           "../../tests/infer/deeppot_dpa2.expected", false, false, -1.0},
          {"dpa3_pytorch_pth", Backend::PyTorch,
           "../../tests/infer/deeppot_dpa3.pth",
           "../../tests/infer/deeppot_dpa3.expected", false, false, -1.0},
          {"dpa3_pytorch_pt2", Backend::PTExpt,
           "../../tests/infer/deeppot_dpa3.pt2",
           "../../tests/infer/deeppot_dpa3.expected", false, false, -1.0},
          {"dpa4_graph_pytorch_pt2", Backend::PTExpt,
           "../../tests/infer/deeppot_dpa4_graph.pt2",
           "../../tests/infer/deeppot_dpa4_graph.expected", true, true, 3e-2}};
}

struct DefaultFParamCase {
  std::string name;
  Backend backend;
  std::string model_path;
  std::string ref_path;
  double double_tol;
  double float_tol;
};

std::vector<DefaultFParamCase> default_fparam_cases() {
  return {{"pytorch_pth", Backend::PyTorch,
           "../../tests/infer/fparam_aparam_default.pth",
           "../../tests/infer/fparam_aparam_default.expected", 1e-7, 1e-4},
          {"pytorch_pt2", Backend::PTExpt,
           "../../tests/infer/fparam_aparam_default.pt2",
           "../../tests/infer/fparam_aparam_default.expected", 1e-7, 1e-4},
          {"jax_savedmodel", Backend::JAX,
           "../../tests/infer/fparam_aparam_default.savedmodel",
           "../../tests/infer/fparam_aparam_default.expected", 1e-7, 1e-4}};
}

template <class Case>
bool optional_archive(const Case&) {
  return false;
}

// LeakSanitizer runs omit incompatible graph archives.
bool optional_archive(const VariantDeepPotCase& param) {
  return param.skip_if_artifact_missing;
}

template <class Case>
class DeepPotTest : public ::testing::TestWithParam<Case> {
 protected:
  deepmd::DeepPot dp;
  std::string converted_model;

  void SetUp() override {
    const auto& param = this->GetParam();
    if (!backend_enabled(param.backend)) {
      GTEST_SKIP() << backend_name(param.backend) << " support is not enabled.";
    }
    if (optional_archive(param) && !path_exists(param.model_path)) {
      GTEST_SKIP() << "Optional archive not generated: " << param.model_path;
    }
    ASSERT_TRUE(path_exists(param.model_path)) << param.model_path;
    if (param.backend == Backend::TensorFlow) {
      converted_model = "deeppot_universal_" + param.name + ".pb";
      deepmd::convert_pbtxt_to_pb(param.model_path, converted_model);
      ASSERT_TRUE(path_exists(converted_model)) << converted_model;
      dp.init(converted_model);
    } else {
      dp.init(param.model_path);
    }
  }

  void TearDown() override {
    if (!converted_model.empty()) {
      remove(converted_model.c_str());
    }
  }
};

using UniversalDeepPotTest = DeepPotTest<ModelCase>;
using VariantDeepPotTest = DeepPotTest<VariantDeepPotCase>;
using FParamAParamDeepPotTest = DeepPotTest<FParamAParamCase>;
using DefaultFParamDeepPotTest = DeepPotTest<DefaultFParamCase>;

template <typename ValueType>
void check_compute_simple(deepmd::DeepPot& dp,
                          const deepmd_test::DeepPotRef& ref,
                          const double tol,
                          const bool use_box = true) {
  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  std::vector<ValueType> box;
  if (use_box) {
    box.assign(deepmd_test::deeppot_box().begin(),
               deepmd_test::deeppot_box().end());
  }
  const std::vector<int> atype = deepmd_test::deeppot_atype();

  double energy = 0.0;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  dp.compute(energy, force, virial, coord, atype, box);

  expect_reference(energy, force, virial, ref, tol);
}

template <typename ValueType>
void check_compute_atomic(deepmd::DeepPot& dp,
                          const deepmd_test::DeepPotRef& ref,
                          const double tol,
                          const bool use_box = true) {
  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  std::vector<ValueType> box;
  if (use_box) {
    box.assign(deepmd_test::deeppot_box().begin(),
               deepmd_test::deeppot_box().end());
  }
  const std::vector<int> atype = deepmd_test::deeppot_atype();

  double energy = 0.0;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  std::vector<ValueType> atomic_energy;
  std::vector<ValueType> atomic_virial;
  dp.compute(energy, force, virial, atomic_energy, atomic_virial, coord, atype,
             box);

  expect_atomic_reference(energy, force, virial, atomic_energy, atomic_virial,
                          ref, tol);
}

template <typename ValueType>
void check_finite_difference(deepmd::DeepPot& dp, const double level = -1.0) {
  class Model : public EnergyModelTest<ValueType> {
    deepmd::DeepPot& dp_;
    const std::vector<int> atype_;

   public:
    Model(deepmd::DeepPot& dp, const std::vector<int>& atype, double level)
        : dp_(dp), atype_(atype) {
      if (level > 0.0) {
        this->level = level;
      }
    }

    void compute(double& energy,
                 std::vector<ValueType>& force,
                 std::vector<ValueType>& virial,
                 const std::vector<ValueType>& coord,
                 const std::vector<ValueType>& box) override {
      dp_.compute(energy, force, virial, coord, atype_, box);
    }
  };

  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  const std::vector<int> atype = deepmd_test::deeppot_atype();
  std::vector<ValueType> box(deepmd_test::deeppot_box().begin(),
                             deepmd_test::deeppot_box().end());
  Model model(dp, atype, level);
  model.test_f(coord, box);
  model.test_v(coord, box);
  box[1] -= 0.4;
  box[2] += 0.5;
  box[4] += 0.2;
  box[3] -= 0.3;
  box[6] -= 0.7;
  box[7] += 0.6;
  model.test_f(coord, box);
  model.test_v(coord, box);
}

template <typename ValueType>
void check_lmp_nlist(deepmd::DeepPot& dp,
                     const deepmd_test::DeepPotRef& ref,
                     const double tol,
                     const double cutoff_scale = 1.0,
                     const bool set_mapping = true) {
  const int natoms = static_cast<int>(deepmd_test::deeppot_atype().size());
  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  const std::vector<int> atype = deepmd_test::deeppot_atype();
  const std::vector<ValueType> box(deepmd_test::deeppot_box().begin(),
                                   deepmd_test::deeppot_box().end());
  const float rc = static_cast<float>(dp.cutoff() * cutoff_scale);
  const int nloc = natoms;
  std::vector<ValueType> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int>> nlist_data;
  _build_nlist<ValueType>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  const int nall = static_cast<int>(coord_cpy.size() / 3);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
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

template <typename ValueType>
void check_lmp_nlist_atomic(deepmd::DeepPot& dp,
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
  std::vector<std::vector<int>> nlist_data;
  _build_nlist<ValueType>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  const int nall = static_cast<int>(coord_cpy.size() / 3);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  if (set_mapping) {
    inlist.mapping = mapping.data();
  }

  for (int ago = 0; ago < 2; ++ago) {
    double energy = 0.0;
    std::vector<ValueType> force_all(nall * 3, 0.0), virial(9, 0.0);
    std::vector<ValueType> atomic_energy_all(nall, 0.0);
    std::vector<ValueType> atomic_virial_all(nall * 9, 0.0);
    dp.compute(energy, force_all, virial, atomic_energy_all, atomic_virial_all,
               coord_cpy, atype_cpy, box, nall - nloc, inlist, ago);

    std::vector<ValueType> force, atomic_energy, atomic_virial;
    _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3);
    _fold_back<ValueType>(atomic_energy, atomic_energy_all, mapping, nloc, nall,
                          1);
    _fold_back<ValueType>(atomic_virial, atomic_virial_all, mapping, nloc, nall,
                          9);
    expect_atomic_reference(energy, force, virial, atomic_energy, atomic_virial,
                            ref, tol);
  }
}

std::vector<std::vector<int>> make_full_nlist_data(const int natoms) {
  std::vector<std::vector<int>> nlist_data(natoms);
  for (int ii = 0; ii < natoms; ++ii) {
    nlist_data[ii].reserve(natoms - 1);
    for (int jj = 0; jj < natoms; ++jj) {
      if (ii != jj) {
        nlist_data[ii].push_back(jj);
      }
    }
  }
  return nlist_data;
}

template <typename ValueType>
void check_no_pbc_lmp_nlist(deepmd::DeepPot& dp,
                            const deepmd_test::DeepPotRef& ref,
                            const double tol,
                            const bool atomic) {
  const int natoms = static_cast<int>(deepmd_test::deeppot_atype().size());
  const std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                                     deepmd_test::deeppot_coord().end());
  const std::vector<int> atype = deepmd_test::deeppot_atype();
  const std::vector<ValueType> box;
  std::vector<std::vector<int>> nlist_data = make_full_nlist_data(natoms);
  std::vector<int> ilist(natoms), numneigh(natoms);
  std::vector<int*> firstneigh(natoms);
  deepmd::InputNlist inlist(natoms, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);

  double energy = 0.0;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  if (atomic) {
    std::vector<ValueType> atomic_energy;
    std::vector<ValueType> atomic_virial;
    dp.compute(energy, force, virial, atomic_energy, atomic_virial, coord,
               atype, box, 0, inlist, 0);
    expect_atomic_reference(energy, force, virial, atomic_energy, atomic_virial,
                            ref, tol);
  } else {
    dp.compute(energy, force, virial, coord, atype, box, 0, inlist, 0);
    expect_reference(energy, force, virial, ref, tol);
  }
}

template <typename ValueType>
void check_lmp_nlist_type_sel(deepmd::DeepPot& dp,
                              const deepmd_test::DeepPotRef& ref,
                              const double tol,
                              const bool atomic,
                              const bool set_mapping = true) {
  constexpr int nvir = 2;
  std::vector<ValueType> coord(deepmd_test::deeppot_coord().begin(),
                               deepmd_test::deeppot_coord().end());
  std::vector<int> atype = deepmd_test::deeppot_atype();
  const std::vector<ValueType> box(deepmd_test::deeppot_box().begin(),
                                   deepmd_test::deeppot_box().end());
  std::vector<ValueType> expected_force(ref.force.begin(), ref.force.end());
  std::vector<ValueType> coord_vir(nvir * 3);
  std::copy(coord.begin(), coord.begin() + nvir * 3, coord_vir.begin());
  coord.insert(coord.begin(), coord_vir.begin(), coord_vir.end());
  atype.insert(atype.begin(), nvir, 2);
  expected_force.insert(expected_force.begin(), nvir * 3, 0.0);

  const int natoms = static_cast<int>(atype.size());
  const int nloc = natoms;
  const float rc = static_cast<float>(dp.cutoff());
  std::vector<ValueType> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int>> nlist_data;
  _build_nlist<ValueType>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  const int nall = static_cast<int>(coord_cpy.size() / 3);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  if (set_mapping) {
    inlist.mapping = mapping.data();
  }

  double energy = 0.0;
  std::vector<ValueType> force_all(nall * 3, 0.0), virial(9, 0.0);
  if (atomic) {
    std::vector<ValueType> atomic_energy, atomic_virial;
    dp.compute(energy, force_all, virial, atomic_energy, atomic_virial,
               coord_cpy, atype_cpy, box, nall - nloc, inlist, 0);
  } else {
    dp.compute(energy, force_all, virial, coord_cpy, atype_cpy, box,
               nall - nloc, inlist, 0);
  }

  std::vector<ValueType> force;
  _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3);
  const std::vector<double> expected_virial = deepmd_test::total_virial(ref);
  ASSERT_EQ(force.size(), expected_force.size());
  EXPECT_NEAR(energy, deepmd_test::total_energy(ref), tol);
  for (size_t ii = 0; ii < expected_force.size(); ++ii) {
    EXPECT_NEAR(force[ii], expected_force[ii], tol);
  }
  for (size_t ii = 0; ii < 9; ++ii) {
    EXPECT_NEAR(virial[ii], expected_virial[ii], tol);
  }
}

template <typename ValueType>
std::vector<ValueType> repeat_values(const std::vector<ValueType>& values,
                                     const int nframes) {
  std::vector<ValueType> repeated;
  repeated.reserve(static_cast<size_t>(nframes) * values.size());
  for (int kk = 0; kk < nframes; ++kk) {
    repeated.insert(repeated.end(), values.begin(), values.end());
  }
  return repeated;
}

template <typename ValueType>
void expect_reference_frames(const std::vector<double>& energy,
                             const std::vector<ValueType>& force,
                             const std::vector<ValueType>& virial,
                             const deepmd_test::DeepPotRef& ref,
                             const double tol,
                             const int nframes) {
  const int natoms = static_cast<int>(ref.atomic_energy.size());
  const std::vector<double> expected_virial = deepmd_test::total_virial(ref);

  ASSERT_EQ(energy.size(), static_cast<size_t>(nframes));
  ASSERT_EQ(force.size(), static_cast<size_t>(nframes * natoms * 3));
  ASSERT_EQ(virial.size(), static_cast<size_t>(nframes * 9));

  for (int kk = 0; kk < nframes; ++kk) {
    EXPECT_NEAR(energy[kk], deepmd_test::total_energy(ref), tol);
    for (int ii = 0; ii < natoms * 3; ++ii) {
      EXPECT_NEAR(force[kk * natoms * 3 + ii], ref.force[ii], tol);
    }
    for (int ii = 0; ii < 9; ++ii) {
      EXPECT_NEAR(virial[kk * 9 + ii], expected_virial[ii], tol);
    }
  }
}

template <typename ValueType>
void expect_atomic_reference_frames(const std::vector<double>& energy,
                                    const std::vector<ValueType>& force,
                                    const std::vector<ValueType>& virial,
                                    const std::vector<ValueType>& atomic_energy,
                                    const std::vector<ValueType>& atomic_virial,
                                    const deepmd_test::DeepPotRef& ref,
                                    const double tol,
                                    const int nframes) {
  const int natoms = static_cast<int>(ref.atomic_energy.size());

  expect_reference_frames(energy, force, virial, ref, tol, nframes);
  ASSERT_EQ(atomic_energy.size(), static_cast<size_t>(nframes * natoms));
  ASSERT_EQ(atomic_virial.size(), static_cast<size_t>(nframes * natoms * 9));

  for (int kk = 0; kk < nframes; ++kk) {
    for (int ii = 0; ii < natoms; ++ii) {
      EXPECT_NEAR(atomic_energy[kk * natoms + ii], ref.atomic_energy[ii], tol);
    }
    for (int ii = 0; ii < natoms * 9; ++ii) {
      EXPECT_NEAR(atomic_virial[kk * natoms * 9 + ii], ref.atomic_virial[ii],
                  tol);
    }
  }
}

template <typename ValueType>
void check_compute_frames_simple(deepmd::DeepPot& dp,
                                 const deepmd_test::DeepPotRef& ref,
                                 const double tol,
                                 const int nframes,
                                 const bool use_box = true) {
  const std::vector<ValueType> coord = repeat_values(
      cast_values<ValueType>(deepmd_test::deeppot_coord()), nframes);
  std::vector<ValueType> box;
  if (use_box) {
    box = repeat_values(cast_values<ValueType>(deepmd_test::deeppot_box()),
                        nframes);
  }
  const std::vector<int> atype = deepmd_test::deeppot_atype();

  std::vector<double> energy;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  dp.compute(energy, force, virial, coord, atype, box);

  expect_reference_frames(energy, force, virial, ref, tol, nframes);
}

template <typename ValueType>
void check_compute_frames_atomic(deepmd::DeepPot& dp,
                                 const deepmd_test::DeepPotRef& ref,
                                 const double tol,
                                 const int nframes) {
  const std::vector<ValueType> coord = repeat_values(
      cast_values<ValueType>(deepmd_test::deeppot_coord()), nframes);
  const std::vector<ValueType> box = repeat_values(
      cast_values<ValueType>(deepmd_test::deeppot_box()), nframes);
  const std::vector<int> atype = deepmd_test::deeppot_atype();

  std::vector<double> energy;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  std::vector<ValueType> atomic_energy;
  std::vector<ValueType> atomic_virial;
  dp.compute(energy, force, virial, atomic_energy, atomic_virial, coord, atype,
             box);

  expect_atomic_reference_frames(energy, force, virial, atomic_energy,
                                 atomic_virial, ref, tol, nframes);
}

template <typename ValueType>
void check_lmp_nlist_frames(deepmd::DeepPot& dp,
                            const deepmd_test::DeepPotRef& ref,
                            const double tol,
                            const int nframes,
                            const bool atomic,
                            const double cutoff_scale = 1.0,
                            const bool set_mapping = true) {
  const int natoms = static_cast<int>(deepmd_test::deeppot_atype().size());
  const std::vector<ValueType> coord =
      cast_values<ValueType>(deepmd_test::deeppot_coord());
  const std::vector<int> atype = deepmd_test::deeppot_atype();
  const std::vector<ValueType> box_frame =
      cast_values<ValueType>(deepmd_test::deeppot_box());
  const std::vector<ValueType> box = repeat_values(box_frame, nframes);
  const float rc = static_cast<float>(dp.cutoff() * cutoff_scale);
  const int nloc = natoms;
  std::vector<ValueType> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int>> nlist_data;
  _build_nlist<ValueType>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box_frame, rc);
  const int nall = static_cast<int>(coord_cpy.size() / 3);
  const std::vector<ValueType> coord_cpy_frames =
      repeat_values(coord_cpy, nframes);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  if (set_mapping) {
    inlist.mapping = mapping.data();
  }

  for (int ago = 0; ago < 2; ++ago) {
    std::vector<double> energy;
    std::vector<ValueType> force_all;
    std::vector<ValueType> virial;
    if (atomic) {
      std::vector<ValueType> atomic_energy_all;
      std::vector<ValueType> atomic_virial_all;
      dp.compute(energy, force_all, virial, atomic_energy_all,
                 atomic_virial_all, coord_cpy_frames, atype_cpy, box,
                 nall - nloc, inlist, ago);

      std::vector<ValueType> force, atomic_energy, atomic_virial;
      _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3, nframes);
      _fold_back<ValueType>(atomic_energy, atomic_energy_all, mapping, nloc,
                            nall, 1, nframes);
      _fold_back<ValueType>(atomic_virial, atomic_virial_all, mapping, nloc,
                            nall, 9, nframes);
      expect_atomic_reference_frames(energy, force, virial, atomic_energy,
                                     atomic_virial, ref, tol, nframes);
    } else {
      dp.compute(energy, force_all, virial, coord_cpy_frames, atype_cpy, box,
                 nall - nloc, inlist, ago);

      std::vector<ValueType> force;
      _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3, nframes);
      expect_reference_frames(energy, force, virial, ref, tol, nframes);
    }
  }
}

template <typename ValueType>
void check_lmp_nlist_type_sel_frames(deepmd::DeepPot& dp,
                                     const deepmd_test::DeepPotRef& ref,
                                     const double tol,
                                     const int nframes,
                                     const bool atomic,
                                     const bool set_mapping = true) {
  constexpr int nvir = 2;
  const std::vector<ValueType> base_coord =
      cast_values<ValueType>(deepmd_test::deeppot_coord());
  std::vector<ValueType> coord_vir(nvir * 3);
  std::copy(base_coord.begin(), base_coord.begin() + nvir * 3,
            coord_vir.begin());

  std::vector<ValueType> coord = base_coord;
  coord.insert(coord.begin(), coord_vir.begin(), coord_vir.end());
  std::vector<int> atype = deepmd_test::deeppot_atype();
  atype.insert(atype.begin(), nvir, 2);
  const std::vector<ValueType> box_frame =
      cast_values<ValueType>(deepmd_test::deeppot_box());
  const std::vector<ValueType> box = repeat_values(box_frame, nframes);

  const int natoms = static_cast<int>(atype.size());
  const int nloc = natoms;
  const float rc = static_cast<float>(dp.cutoff());
  std::vector<ValueType> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int>> nlist_data;
  _build_nlist<ValueType>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box_frame, rc);
  const int nall = static_cast<int>(coord_cpy.size() / 3);
  const std::vector<ValueType> coord_cpy_frames =
      repeat_values(coord_cpy, nframes);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  if (set_mapping) {
    inlist.mapping = mapping.data();
  }

  std::vector<double> energy;
  std::vector<ValueType> force_all;
  std::vector<ValueType> virial;
  if (atomic) {
    std::vector<ValueType> atomic_energy, atomic_virial;
    dp.compute(energy, force_all, virial, atomic_energy, atomic_virial,
               coord_cpy_frames, atype_cpy, box, nall - nloc, inlist, 0);
  } else {
    dp.compute(energy, force_all, virial, coord_cpy_frames, atype_cpy, box,
               nall - nloc, inlist, 0);
  }

  std::vector<ValueType> force;
  _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3, nframes);

  const std::vector<double> expected_virial = deepmd_test::total_virial(ref);
  std::vector<ValueType> expected_force_frame(ref.force.begin(),
                                              ref.force.end());
  expected_force_frame.insert(expected_force_frame.begin(), nvir * 3, 0.0);
  const std::vector<ValueType> expected_force =
      repeat_values(expected_force_frame, nframes);

  ASSERT_EQ(energy.size(), static_cast<size_t>(nframes));
  ASSERT_EQ(force.size(), expected_force.size());
  ASSERT_EQ(virial.size(), static_cast<size_t>(nframes * 9));
  for (int kk = 0; kk < nframes; ++kk) {
    EXPECT_NEAR(energy[kk], deepmd_test::total_energy(ref), tol);
    for (size_t ii = 0; ii < expected_force_frame.size(); ++ii) {
      EXPECT_NEAR(force[kk * expected_force_frame.size() + ii],
                  expected_force_frame[ii], tol);
    }
    for (size_t ii = 0; ii < 9; ++ii) {
      EXPECT_NEAR(virial[kk * 9 + ii], expected_virial[ii], tol);
    }
  }
}

template <typename ValueType>
void check_fparam_compute_simple(deepmd::DeepPot& dp,
                                 const deepmd_test::DeepPotRef& ref,
                                 const double tol,
                                 const std::vector<double>& fparam_values) {
  const std::vector<ValueType> coord =
      cast_values<ValueType>(deepmd_test::deeppot_coord());
  const std::vector<int> atype = deepmd_test::fparam_aparam_atype();
  const std::vector<ValueType> box =
      cast_values<ValueType>(deepmd_test::deeppot_box());
  const std::vector<ValueType> fparam = cast_values<ValueType>(fparam_values);
  const std::vector<ValueType> aparam =
      cast_values<ValueType>(deepmd_test::aparam_value());

  double energy = 0.0;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  dp.compute(energy, force, virial, coord, atype, box, fparam, aparam);

  expect_reference(energy, force, virial, ref, tol);
}

template <typename ValueType>
void check_fparam_compute_atomic(deepmd::DeepPot& dp,
                                 const deepmd_test::DeepPotRef& ref,
                                 const double tol,
                                 const std::vector<double>& fparam_values) {
  const std::vector<ValueType> coord =
      cast_values<ValueType>(deepmd_test::deeppot_coord());
  const std::vector<int> atype = deepmd_test::fparam_aparam_atype();
  const std::vector<ValueType> box =
      cast_values<ValueType>(deepmd_test::deeppot_box());
  const std::vector<ValueType> fparam = cast_values<ValueType>(fparam_values);
  const std::vector<ValueType> aparam =
      cast_values<ValueType>(deepmd_test::aparam_value());

  double energy = 0.0;
  std::vector<ValueType> force;
  std::vector<ValueType> virial;
  std::vector<ValueType> atomic_energy;
  std::vector<ValueType> atomic_virial;
  dp.compute(energy, force, virial, atomic_energy, atomic_virial, coord, atype,
             box, fparam, aparam);

  expect_atomic_reference(energy, force, virial, atomic_energy, atomic_virial,
                          ref, tol);
}

template <typename ValueType>
void check_fparam_lmp_nlist(deepmd::DeepPot& dp,
                            const deepmd_test::DeepPotRef& ref,
                            const double tol,
                            const std::vector<double>& fparam_values,
                            const bool atomic,
                            const double cutoff_scale = 1.0,
                            const int ago_count = 2) {
  const int natoms =
      static_cast<int>(deepmd_test::fparam_aparam_atype().size());
  const std::vector<ValueType> coord =
      cast_values<ValueType>(deepmd_test::deeppot_coord());
  const std::vector<int> atype = deepmd_test::fparam_aparam_atype();
  const std::vector<ValueType> box =
      cast_values<ValueType>(deepmd_test::deeppot_box());
  const std::vector<ValueType> fparam = cast_values<ValueType>(fparam_values);
  const std::vector<ValueType> aparam =
      cast_values<ValueType>(deepmd_test::aparam_value());
  const float rc = static_cast<float>(dp.cutoff() * cutoff_scale);
  const int nloc = natoms;
  std::vector<ValueType> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int>> nlist_data;
  _build_nlist<ValueType>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  const int nall = static_cast<int>(coord_cpy.size() / 3);
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  inlist.mapping = mapping.data();

  for (int ago = 0; ago < ago_count; ++ago) {
    double energy = 0.0;
    std::vector<ValueType> force_all(nall * 3, 0.0);
    std::vector<ValueType> virial(9, 0.0);
    if (atomic) {
      std::vector<ValueType> atomic_energy_all(nall, 0.0);
      std::vector<ValueType> atomic_virial_all(nall * 9, 0.0);
      dp.compute(energy, force_all, virial, atomic_energy_all,
                 atomic_virial_all, coord_cpy, atype_cpy, box, nall - nloc,
                 inlist, ago, fparam, aparam);

      std::vector<ValueType> force, atomic_energy, atomic_virial;
      _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3);
      _fold_back<ValueType>(atomic_energy, atomic_energy_all, mapping, nloc,
                            nall, 1);
      _fold_back<ValueType>(atomic_virial, atomic_virial_all, mapping, nloc,
                            nall, 9);
      expect_atomic_reference(energy, force, virial, atomic_energy,
                              atomic_virial, ref, tol);
    } else {
      dp.compute(energy, force_all, virial, coord_cpy, atype_cpy, box,
                 nall - nloc, inlist, ago, fparam, aparam);

      std::vector<ValueType> force;
      _fold_back<ValueType>(force, force_all, mapping, nloc, nall, 3);
      expect_reference(energy, force, virial, ref, tol);
    }
  }
}

template <typename T>
void check_periodic(deepmd::DeepPot& dp,
                    const deepmd_test::DeepPotRef& ref,
                    double tol,
                    bool set_mapping,
                    double finite_difference_tol = -1.0) {
  SCOPED_TRACE("periodic");
  check_finite_difference<T>(dp, finite_difference_tol);
  check_lmp_nlist<T>(dp, ref, tol, 1.0, set_mapping);
  check_lmp_nlist_atomic<T>(dp, ref, tol, set_mapping);
  check_lmp_nlist<T>(dp, ref, tol, 2.0, set_mapping);
  check_lmp_nlist_type_sel<T>(dp, ref, tol, false, set_mapping);
}

template <typename T>
void check_model(deepmd::DeepPot& dp, const ModelCase& param, double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  const auto& ref = *param.ref;
  const bool mapping = param.supports_lmp_nlist_mapping;
  check_compute_simple<T>(dp, ref, tol);
  check_compute_atomic<T>(dp, ref, tol);
  check_periodic<T>(dp, ref, tol, mapping);
  check_lmp_nlist_skin_below_model_width<T>(dp, ref, tol, mapping);
  check_lmp_nlist_type_sel<T>(dp, ref, tol, true, mapping);
  if (param.backend == Backend::PTExpt) {
    // The dense external-list path also accepts ghosts without an owner map.
    check_lmp_nlist<T>(dp, ref, tol, 1.0, false);
    check_lmp_nlist<T>(dp, ref, tol, 2.0, false);
    check_lmp_nlist_skin_below_model_width<T>(dp, ref, tol, false);
    check_lmp_nlist_type_sel<T>(dp, ref, tol, false, false);
  }
  if (param.no_pbc_ref) {
    check_compute_atomic<T>(dp, *param.no_pbc_ref, tol, false);
    check_compute_simple<T>(dp, *param.no_pbc_ref, tol, false);
  }
  if (param.supports_nframes) {
    SCOPED_TRACE("two frames");
    check_compute_frames_simple<T>(dp, ref, tol, 2);
    check_compute_frames_atomic<T>(dp, ref, tol, 2);
    check_lmp_nlist_frames<T>(dp, ref, tol, 2, false, 1.0, mapping);
    check_lmp_nlist_frames<T>(dp, ref, tol, 2, true, 1.0, mapping);
    check_lmp_nlist_frames<T>(dp, ref, tol, 2, false, 2.0, mapping);
    check_lmp_nlist_type_sel_frames<T>(dp, ref, tol, 2, false, mapping);
    check_lmp_nlist_type_sel_frames<T>(dp, ref, tol, 2, true, mapping);
    if (param.no_pbc_ref) {
      check_compute_frames_simple<T>(dp, *param.no_pbc_ref, tol, 2, false);
    }
  }
}

TEST_P(UniversalDeepPotTest, Inference) {
  const auto& param = GetParam();
  const auto& ref = *param.ref;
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
  check_model<double>(dp, param, param.double_tol);
  if (param.supports_float) {
    check_model<float>(dp, param, param.float_tol);
  }
}

template <typename T>
void check_variant(deepmd::DeepPot& dp,
                   const VariantDeepPotCase& param,
                   const deepmd_test::DeepPotRef& ref,
                   const deepmd_test::DeepPotRef& no_pbc_ref,
                   double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  check_compute_simple<T>(dp, ref, tol);
  check_compute_atomic<T>(dp, ref, tol);
  if (param.backend == Backend::TensorFlow ||
      param.backend == Backend::PTExpt) {
    check_periodic<T>(dp, ref, tol, true,
                      std::is_same<T, float>::value
                          ? param.float_finite_difference_tol
                          : -1.0);
  }

  SCOPED_TRACE("nonperiodic");
  check_compute_simple<T>(dp, no_pbc_ref, tol, false);
  if (param.no_pbc_atomic) {
    check_compute_atomic<T>(dp, no_pbc_ref, tol, false);
  }
  if (param.backend != Backend::TensorFlow) {
    check_no_pbc_lmp_nlist<T>(dp, no_pbc_ref, tol, false);
    if (param.no_pbc_atomic) {
      check_no_pbc_lmp_nlist<T>(dp, no_pbc_ref, tol, true);
    }
  }
}

TEST_P(VariantDeepPotTest, Inference) {
  const auto& param = GetParam();
  deepmd_test::DeepPotRef periodic, nonperiodic;
  if (param.backend == Backend::TensorFlow) {
    periodic = deepmd_test::tf_deeppot_r_ref();
    nonperiodic = deepmd_test::tf_deeppot_r_no_pbc_ref();
  } else if (param.backend == Backend::JAX) {
    periodic = deepmd_test::jax_dpa_deeppot_ref();
    nonperiodic = deepmd_test::jax_dpa_deeppot_no_pbc_ref();
  } else {
    deepmd_test::ExpectedRef file;
    file.load(param.ref_path);
    periodic = read_reference(file, "pbc");
    nonperiodic = read_reference(file, "nopbc");
  }
  const bool jax = param.backend == Backend::JAX;
  check_variant<double>(dp, param, periodic, nonperiodic, jax ? 1e-7 : 1e-10);
  check_variant<float>(dp, param, periodic, nonperiodic, jax ? 1e-1 : 1e-4);
}

template <typename T>
void check_fparam(deepmd::DeepPot& dp,
                  const deepmd_test::DeepPotRef& ref,
                  double tol) {
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));
  const auto& fparam = deepmd_test::fparam_value();
  check_fparam_compute_atomic<T>(dp, ref, tol, fparam);
  check_fparam_compute_simple<T>(dp, ref, tol, fparam);
  check_fparam_lmp_nlist<T>(dp, ref, tol, fparam, false);
  check_fparam_lmp_nlist<T>(dp, ref, tol, fparam, true);
  check_fparam_lmp_nlist<T>(dp, ref, tol, fparam, false, 2.0);
}

void JAXRejectsMissingRequiredFParam(deepmd::DeepPot& dp) {
  const std::vector<double> coord = deepmd_test::deeppot_coord();
  const std::vector<int> atype = deepmd_test::fparam_aparam_atype();
  const std::vector<double> box = deepmd_test::deeppot_box();
  const std::vector<double> aparam = deepmd_test::aparam_value();
  double energy = 0.0;
  std::vector<double> force, virial;

  EXPECT_THROW(dp.compute(energy, force, virial, coord, atype, box,
                          std::vector<double>{}, aparam),
               deepmd::deepmd_exception);
}

void JAXBroadcastsSingleFrameAParam(deepmd::DeepPot& dp,
                                    const deepmd_test::DeepPotRef& ref,
                                    double tol) {
  const int nframes = 2;
  const std::vector<double> coord =
      repeat_values(deepmd_test::deeppot_coord(), nframes);
  const std::vector<double> box =
      repeat_values(deepmd_test::deeppot_box(), nframes);
  const std::vector<int>& atype = deepmd_test::fparam_aparam_atype();
  const std::vector<double>& fparam = deepmd_test::fparam_value();
  // natoms * dim_aparam values are shared by all frames.
  const std::vector<double>& aparam = deepmd_test::aparam_value();

  std::vector<double> energy, force, virial;
  dp.compute(energy, force, virial, coord, atype, box, fparam, aparam);
  expect_reference_frames(energy, force, virial, ref, tol, nframes);

  const std::vector<double> short_aparam(aparam.begin(), aparam.end() - 1);
  EXPECT_THROW(dp.compute(energy, force, virial, coord, atype, box, fparam,
                          short_aparam),
               deepmd::deepmd_exception);
}

void JAXZeroesReusedOutputsWithoutRealAtoms(deepmd::DeepPot& dp) {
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

void JAXGrowsSmallNallPadding(deepmd::DeepPot& dp,
                              const deepmd_test::DeepPotRef& ref,
                              double tol) {
  // Prime the padding cache with a ghost-free nlist: nall == nloc == 6, so
  // the cached padding is int(6 * 1.05) == 6.
  const std::vector<int>& atype = deepmd_test::fparam_aparam_atype();
  const int natoms = static_cast<int>(atype.size());
  std::vector<std::vector<int>> nlist_data = make_full_nlist_data(natoms);
  std::vector<int> ilist(natoms), numneigh(natoms);
  std::vector<int*> firstneigh(natoms);
  deepmd::InputNlist inlist(natoms, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  double energy = 0.0;
  std::vector<double> force, virial;
  dp.compute(energy, force, virial, deepmd_test::deeppot_coord(), atype,
             std::vector<double>{}, 0, inlist, 0, deepmd_test::fparam_value(),
             deepmd_test::aparam_value());

  // Same nloc with ghost atoms: growing the small cached padding used to loop
  // forever because int(n * 1.05) == n for n < 20.
  check_fparam_lmp_nlist<double>(dp, ref, tol, deepmd_test::fparam_value(),
                                 false);
}

TEST_P(FParamAParamDeepPotTest, Inference) {
  const auto& param = GetParam();
  const auto ref = fparam_reference(param);
  EXPECT_EQ(dp.dim_fparam(), 1);
  EXPECT_EQ(dp.dim_aparam(), 1);
  EXPECT_FALSE(dp.has_default_fparam());
  if (param.backend == Backend::PTExpt) {
    std::string type_map;
    dp.get_type_map(type_map);
    EXPECT_FALSE(type_map.empty());
    EXPECT_GT(dp.cutoff(), 0.0);
    EXPECT_LT(dp.cutoff(), 100.0);
  }
  if (param.backend == Backend::JAX) {
    // Exercise padding growth before other calls populate the shape cache.
    JAXGrowsSmallNallPadding(dp, ref, param.double_tol);
    JAXBroadcastsSingleFrameAParam(dp, ref, param.double_tol);
    JAXZeroesReusedOutputsWithoutRealAtoms(dp);
  }
  check_fparam<double>(dp, ref, param.double_tol);
  check_fparam<float>(dp, ref, param.float_tol);
  if (param.backend == Backend::JAX) {
    JAXRejectsMissingRequiredFParam(dp);
  }
}

void JAXRejectsInvalidFParamSize(deepmd::DeepPot& dp) {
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

TEST_P(DefaultFParamDeepPotTest, Inference) {
  const auto& param = GetParam();
  EXPECT_EQ(dp.dim_fparam(), 1);
  EXPECT_EQ(dp.dim_aparam(), 1);
  EXPECT_TRUE(dp.has_default_fparam());
  deepmd_test::ExpectedRef file;
  file.load(param.ref_path);
  for (const bool use_default : {true, false}) {
    SCOPED_TRACE(use_default ? "stored default" : "explicit override");
    const auto ref = read_reference(file, use_default ? "default" : "override");
    std::vector<double> fparam;
    if (!use_default) {
      fparam = {0.5};
    }
    check_fparam_compute_simple<double>(dp, ref, param.double_tol, fparam);
    check_fparam_compute_simple<float>(dp, ref, param.float_tol, fparam);
    check_fparam_lmp_nlist<double>(dp, ref, param.double_tol, fparam, false,
                                   1.0, 1);
    check_fparam_lmp_nlist<float>(dp, ref, param.float_tol, fparam, false, 1.0,
                                  1);
    if (param.backend == Backend::JAX) {
      const int nframes = 2;
      std::vector<double> energy, force, virial;
      dp.compute(energy, force, virial,
                 repeat_values(deepmd_test::deeppot_coord(), nframes),
                 deepmd_test::fparam_aparam_atype(),
                 repeat_values(deepmd_test::deeppot_box(), nframes), fparam,
                 repeat_values(deepmd_test::aparam_value(), nframes));
      expect_reference_frames(energy, force, virial, ref, param.double_tol,
                              nframes);
    }
  }
  if (param.backend == Backend::JAX) {
    JAXRejectsInvalidFParamSize(dp);
  }
}

INSTANTIATE_TEST_SUITE_P(
    AvailableBackends,
    UniversalDeepPotTest,
    ::testing::ValuesIn(model_cases()),
    [](const ::testing::TestParamInfo<UniversalDeepPotTest::ParamType>& info) {
      return info.param.name;
    });

INSTANTIATE_TEST_SUITE_P(
    ModelVariants,
    VariantDeepPotTest,
    ::testing::ValuesIn(variant_deeppot_cases()),
    [](const ::testing::TestParamInfo<VariantDeepPotTest::ParamType>& info) {
      return info.param.name;
    });

INSTANTIATE_TEST_SUITE_P(
    FParamAParamBackends,
    FParamAParamDeepPotTest,
    ::testing::ValuesIn(fparam_aparam_cases()),
    [](const ::testing::TestParamInfo<FParamAParamDeepPotTest::ParamType>&
           info) { return info.param.name; });

INSTANTIATE_TEST_SUITE_P(
    DefaultFParamBackends,
    DefaultFParamDeepPotTest,
    ::testing::ValuesIn(default_fparam_cases()),
    [](const ::testing::TestParamInfo<DefaultFParamDeepPotTest::ParamType>&
           info) { return info.param.name; });

}  // namespace
