// SPDX-License-Identifier: LGPL-3.0-or-later
#include "Runtime.h"

#include "DeepPotPTExpt.h"
#include "DeepSpinPTExpt.h"
#include "NativeSpinPTExpt.h"
#include "TensorBackend.h"
#include "modelPTExpt.h"

namespace deepmd {
namespace {

std::shared_ptr<DeepPotBackend> load_potential(const std::string& model,
                                               int rank) {
  return ptexpt::translate_error([&] {
    ptexpt::ModelPackage package(model, rank);
    return std::make_shared<DeepPotPTExpt>(package);
  });
}

std::shared_ptr<DeepSpinBackend> load_spin(const std::string& model, int rank) {
  return ptexpt::translate_error([&]() -> std::shared_ptr<DeepSpinBackend> {
    ptexpt::ModelPackage package(model, rank);
    switch (package.program.spin_scheme) {
      case ptexpt::SpinScheme::Native:
        return std::make_shared<NativeSpinPTExpt>(package);
      case ptexpt::SpinScheme::Virtual:
        return std::make_shared<DeepSpinPTExpt>(package);
      default:
        throw deepmd_exception("DeepSpin requires a spin model.");
    }
  });
}

std::shared_ptr<DeepTensorBackend> load_tensor(const std::string& model,
                                               int rank) {
  return ptexpt::translate_error([&] {
    ptexpt::ModelPackage package(model, rank);
    return ptexpt::load_tensor(package);
  });
}

}  // namespace
}  // namespace deepmd

extern "C" const deepmd::Runtime* deepmd_runtime_v2(int cxx_abi) noexcept {
  static const deepmd::Runtime runtime{deepmd::load_potential,
                                       deepmd::load_spin, deepmd::load_tensor};
  return cxx_abi == deepmd::kRuntimeCxxAbi ? &runtime : nullptr;
}
