// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <string>
#include <vector>

#include "DeepPotPTExpt.h"
#include "deeppot_universal_data.h"
#include "expected_ref.h"

namespace deepmd_test {
namespace universal {

enum class Backend { TensorFlow, PyTorch, PTExpt, JAX, Paddle };

struct ModelCase {
  std::string name;
  Backend backend;
  std::string model_path;
  bool convert_pbtxt;
  const DeepPotRef* ref;
  const DeepPotRef* no_pbc_ref;
  double double_tol;
  double float_tol;
  bool supports_float;
  bool supports_nframes;
  bool supports_lmp_nlist_mapping;
};

struct FParamAParamCase {
  std::string name;
  Backend backend;
  std::string model_path;
  bool convert_pbtxt;
  const DeepPotRef* builtin_ref;
  std::string ref_path;
  double double_tol;
  double float_tol;
};

inline bool path_exists(const std::string& path) {
  struct stat statbuf;
  return stat(path.c_str(), &statbuf) == 0;
}

inline bool backend_enabled(Backend backend) {
  switch (backend) {
    case Backend::TensorFlow:
#ifdef BUILD_TENSORFLOW
      return true;
#else
      return false;
#endif
    case Backend::PyTorch:
#ifdef BUILD_PYTORCH
      return true;
#else
      return false;
#endif
    case Backend::PTExpt:
#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
      return true;
#else
      return false;
#endif
    case Backend::JAX:
#ifdef BUILD_JAX
      return true;
#else
      return false;
#endif
    case Backend::Paddle:
#ifdef BUILD_PADDLE
      return true;
#else
      return false;
#endif
  }
  return false;
}

inline std::string backend_name(Backend backend) {
  switch (backend) {
    case Backend::TensorFlow:
      return "TensorFlow";
    case Backend::PyTorch:
      return "PyTorch";
    case Backend::PTExpt:
      return "PTExpt";
    case Backend::JAX:
      return "JAX";
    case Backend::Paddle:
      return "Paddle";
  }
  return "Unknown";
}

inline std::vector<ModelCase> model_cases() {
  return {
      {"tensorflow_pb", Backend::TensorFlow, "../../tests/infer/deeppot.pbtxt",
       /*convert_pbtxt=*/true, &tf_deeppot_ref(), &tf_deeppot_no_pbc_ref(),
       1e-10, 1e-4,
       /*supports_float=*/true,
       /*supports_nframes=*/true,
       /*supports_lmp_nlist_mapping=*/true},
      {"pytorch_pth", Backend::PyTorch, "../../tests/infer/deeppot_sea.pth",
       /*convert_pbtxt=*/false, &sea_deeppot_ref(), &sea_deeppot_no_pbc_ref(),
       1e-10, 1e-4,
       /*supports_float=*/true,
       /*supports_nframes=*/false,
       /*supports_lmp_nlist_mapping=*/true},
      {"pytorch_pt2", Backend::PTExpt, "../../tests/infer/deeppot_sea.pt2",
       /*convert_pbtxt=*/false, &sea_deeppot_ref(), &sea_deeppot_no_pbc_ref(),
       1e-10, 1e-4,
       /*supports_float=*/true,
       /*supports_nframes=*/false,
       /*supports_lmp_nlist_mapping=*/true},
      {"jax_savedmodel", Backend::JAX,
       "../../tests/infer/deeppot_sea.savedmodel",
       /*convert_pbtxt=*/false, &sea_deeppot_ref(), nullptr, 1e-10, 1e-4,
       /*supports_float=*/true,
       /*supports_nframes=*/false,
       /*supports_lmp_nlist_mapping=*/true},
      {"tf2_savedmodeltf", Backend::JAX,
       "../../tests/infer/deeppot_sea.savedmodeltf",
       /*convert_pbtxt=*/false, &sea_deeppot_ref(), nullptr, 1e-10, 1e-4,
       /*supports_float=*/true,
       /*supports_nframes=*/false,
       /*supports_lmp_nlist_mapping=*/true},
      {"paddle_json", Backend::Paddle, "../../tests/infer/deeppot_sea.json",
       /*convert_pbtxt=*/false, &sea_deeppot_ref(), nullptr, 1e-7, 1e-4,
       /*supports_float=*/false,
       /*supports_nframes=*/false,
       /*supports_lmp_nlist_mapping=*/false}};
}

inline std::vector<FParamAParamCase> fparam_aparam_cases() {
  return {
      {"tensorflow_pb", Backend::TensorFlow,
       "../../tests/infer/fparam_aparam.pbtxt",
       /*convert_pbtxt=*/true, &tf_fparam_aparam_ref(), "", 1e-10, 1e-4},
      {"pytorch_pth", Backend::PyTorch, "../../tests/infer/fparam_aparam.pth",
       /*convert_pbtxt=*/false, nullptr,
       "../../tests/infer/fparam_aparam.expected", 1e-7, 1e-4},
      {"pytorch_pt2", Backend::PTExpt, "../../tests/infer/fparam_aparam.pt2",
       /*convert_pbtxt=*/false, nullptr,
       "../../tests/infer/fparam_aparam.expected", 1e-7, 1e-4},
      {"jax_savedmodel", Backend::JAX,
       "../../tests/infer/fparam_aparam.savedmodel",
       /*convert_pbtxt=*/false, nullptr,
       "../../tests/infer/fparam_aparam.expected", 1e-7, 1e-4}};
}

inline DeepPotRef read_reference(const ExpectedRef& file,
                                 const std::string& section) {
  DeepPotRef ref;
  ref.atomic_energy = file.get(section, "expected_e");
  ref.force = file.get(section, "expected_f");
  ref.atomic_virial = file.get(section, "expected_v");
  return ref;
}

inline DeepPotRef fparam_reference(const FParamAParamCase& param) {
  if (param.builtin_ref != nullptr) {
    return *param.builtin_ref;
  }
  ExpectedRef file;
  file.load(param.ref_path);
  return read_reference(file, "default");
}

template <typename ValueType>
std::vector<ValueType> cast_values(const std::vector<double>& values) {
  return std::vector<ValueType>(values.begin(), values.end());
}

template <typename ValueType>
void expect_reference(const double energy,
                      const std::vector<ValueType>& force,
                      const std::vector<ValueType>& virial,
                      const DeepPotRef& ref,
                      const double tol) {
  const int natoms = static_cast<int>(ref.atomic_energy.size());
  const std::vector<double> expected_virial = total_virial(ref);

  ASSERT_EQ(force.size(), static_cast<size_t>(natoms * 3));
  ASSERT_EQ(virial.size(), 9U);
  ASSERT_EQ(ref.force.size(), static_cast<size_t>(natoms * 3));
  ASSERT_EQ(ref.atomic_virial.size(), static_cast<size_t>(natoms * 9));

  EXPECT_NEAR(energy, total_energy(ref), tol);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_NEAR(force[ii], ref.force[ii], tol);
  }
  for (size_t ii = 0; ii < 9; ++ii) {
    EXPECT_NEAR(virial[ii], expected_virial[ii], tol);
  }
}

template <typename ValueType>
void expect_atomic_reference(const double energy,
                             const std::vector<ValueType>& force,
                             const std::vector<ValueType>& virial,
                             const std::vector<ValueType>& atomic_energy,
                             const std::vector<ValueType>& atomic_virial,
                             const DeepPotRef& ref,
                             const double tol) {
  const int natoms = static_cast<int>(ref.atomic_energy.size());

  expect_reference(energy, force, virial, ref, tol);
  ASSERT_EQ(atomic_energy.size(), static_cast<size_t>(natoms));
  ASSERT_EQ(atomic_virial.size(), static_cast<size_t>(natoms * 9));

  for (int ii = 0; ii < natoms; ++ii) {
    EXPECT_NEAR(atomic_energy[ii], ref.atomic_energy[ii], tol);
  }
  for (int ii = 0; ii < natoms * 9; ++ii) {
    EXPECT_NEAR(atomic_virial[ii], ref.atomic_virial[ii], tol);
  }
}

}  // namespace universal
}  // namespace deepmd_test
