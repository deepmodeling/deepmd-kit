// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepPotPTExpt.h"
#include "DeepSpinPTExpt.h"
#include "NativeSpinPTExpt.h"

#ifdef BUILD_PYTORCH

#include <exception>
#include <memory>
#include <string>

#include "BackendPluginFactory.h"

#if BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN
#include "modelPTExpt.h"
#endif

extern "C" void* deepmd_create_deeppot_backend_v4(const char* model,
                                                  int gpu_rank,
                                                  const char* file_content,
                                                  std::size_t file_content_size,
                                                  char** error_message) {
#if BUILD_PT_EXPT
  return deepmd::plugin::create_deeppot_backend<deepmd::DeepPotPTExpt>(
      model, gpu_rank, file_content, file_content_size, error_message);
#else
  deepmd::plugin::set_error_message(
      error_message,
      "PyTorch Exportable backend is not available (missing AOTInductor "
      "headers at build time)");
  return nullptr;
#endif
}

extern "C" void deepmd_delete_deeppot_backend_v4(void* backend) {
  deepmd::plugin::delete_deeppot_backend(backend);
}

extern "C" void* deepmd_create_deepspin_backend_v5(
    const char* model,
    int gpu_rank,
    const char* file_content,
    std::size_t file_content_size,
    char** error_message) {
#if BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN
  try {
    const std::string content(file_content == nullptr ? "" : file_content,
                              file_content_size);
    deepmd::ptexpt::ModelPackage package(model ? model : "", gpu_rank, content);
    using deepmd::ptexpt::SpinScheme;
    if (package.program.spin_scheme == SpinScheme::None) {
      throw deepmd::deepmd_exception("DeepSpin requires a spin model.");
    }
    std::unique_ptr<deepmd::DeepSpinBackend> backend;
    if (package.program.spin_scheme == SpinScheme::Native) {
      backend = package.make_spin_backend<deepmd::NativeSpinPTExpt>();
    } else {
      backend = package.make_spin_backend<deepmd::DeepSpinPTExpt>();
    }
    return backend.release();
  } catch (const std::exception& error) {
    deepmd::plugin::set_error_message(error_message, error.what());
  } catch (...) {
    deepmd::plugin::set_error_message(error_message,
                                      "unknown backend plugin error");
  }
  return nullptr;
#elif BUILD_PT_EXPT_SPIN
  return deepmd::plugin::create_deepspin_backend<deepmd::DeepSpinPTExpt>(
      model, gpu_rank, file_content, file_content_size, error_message);
#else
  deepmd::plugin::set_error_message(
      error_message,
      "PyTorch Exportable spin backend is not available (missing AOTInductor "
      "headers at build time)");
  return nullptr;
#endif
}

extern "C" void deepmd_delete_deepspin_backend_v5(void* backend) {
  deepmd::plugin::delete_deepspin_backend(backend);
}

extern "C" void deepmd_free_backend_error_v1(char* error_message) {
  deepmd::plugin::free_error_message(error_message);
}

#endif  // BUILD_PYTORCH
