// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/Parallel.h>

#include <iostream>
#include <mutex>

#include "Runtime.h"
#include "common.h"
#include "model/NativeSpinModel.h"
#include "model/PotentialModel.h"
#include "model/VirtualSpinModel.h"
#include "session/package.h"

namespace deepmd {
namespace {

// PyTorch permits one inter-op setting before parallel work starts. Keep
// the host's pool when it is already initialized. Intra-op settings can
// be thread-local and apply on each thread that loads a model.
void configure_threads() {
  int intra, inter;
  get_env_nthreads(intra, inter);
  if (inter) {
    static std::once_flag configured;
    std::call_once(configured, [inter] {
      if (static_cast<std::size_t>(inter) == at::get_num_interop_threads()) {
        return;
      }
      try {
        at::set_num_interop_threads(inter);
      } catch (const c10::Error& error) {
        std::cerr << "WARNING: Cannot set the inter-op thread count to "
                  << inter << ". Keeping the host setting of "
                  << at::get_num_interop_threads() << ". "
                  << error.what_without_backtrace() << std::endl;
      }
    });
  }
  if (intra) {
    at::set_num_threads(intra);
  }
}

std::shared_ptr<DeepPotBackend> load_potential(const std::string& model,
                                               int rank) {
  return runtime::translate_error([&] {
    runtime::ModelPackage package(model, rank);
    configure_threads();
    if (package.program.spin_scheme != runtime::SpinScheme::None) {
      throw deepmd_exception("Spin models require DeepSpin.");
    }
    return std::make_shared<runtime::PotentialModel>(package);
  });
}

std::shared_ptr<DeepSpinBackend> load_spin(const std::string& model, int rank) {
  return runtime::translate_error([&]() -> std::shared_ptr<DeepSpinBackend> {
    runtime::ModelPackage package(model, rank);
    configure_threads();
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
    configure_threads();
    return runtime::load_tensor(package);
  });
}

}  // namespace
}  // namespace deepmd

extern "C" const deepmd::Runtime* deepmd_model_runtime_v1(
    int cxx_abi) noexcept {
  static const deepmd::Runtime runtime{deepmd::load_potential,
                                       deepmd::load_spin, deepmd::load_tensor};
  return cxx_abi == deepmd::kRuntimeCxxAbi ? &runtime : nullptr;
}
