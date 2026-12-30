// SPDX-License-Identifier: LGPL-3.0-or-later
#include "Runtime.h"

#include "model/NativeSpinModel.h"
#include "model/PotentialModel.h"
#include "model/VirtualSpinModel.h"
#include "session/package.h"

namespace deepmd {
namespace {

std::shared_ptr<DeepPotBackend> load_potential(const std::string& model,
                                               int rank) {
  return runtime::translate_error([&] {
    runtime::ModelPackage package(model, rank);
    if (package.program.spin_scheme != runtime::SpinScheme::None) {
      throw deepmd_exception("Spin models require DeepSpin.");
    }
    return std::make_shared<runtime::PotentialModel>(package);
  });
}

std::shared_ptr<DeepSpinBackend> load_spin(const std::string& model, int rank) {
  return runtime::translate_error([&]() -> std::shared_ptr<DeepSpinBackend> {
    runtime::ModelPackage package(model, rank);
    switch (package.program.spin_scheme) {
      case runtime::SpinScheme::Native:
        return std::make_shared<runtime::NativeSpinModel>(package);
      case runtime::SpinScheme::Virtual:
        return std::make_shared<runtime::VirtualSpinModel>(package);
      default:
        throw deepmd_exception("DeepSpin requires a spin model.");
    }
  });
}

std::shared_ptr<DeepTensorBackend> load_tensor(const std::string& model,
                                               int rank) {
  return runtime::translate_error([&] {
    runtime::ModelPackage package(model, rank);
    return runtime::load_tensor(package);
  });
}

}  // namespace
}  // namespace deepmd

extern "C" const deepmd::Runtime* deepmd_runtime_v4(int cxx_abi) noexcept {
  static const deepmd::Runtime runtime{deepmd::load_potential,
                                       deepmd::load_spin, deepmd::load_tensor};
  return cxx_abi == deepmd::kRuntimeCxxAbi ? &runtime : nullptr;
}
